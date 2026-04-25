# model_memory.py
#
# This file creates a "memory-augmented" language model.
#
# The base model is Qwen:
#     - loaded from Hugging Face
#     - frozen, meaning we do NOT train the Qwen weights
#
# The new trainable parts are:
#     - router: decides what memory to search for
#     - keys: address vectors for memory slots
#     - values: actual memory vectors stored in a table
#     - value projection: reshapes memory into something useful for Qwen
#     - gate: decides how strongly to inject memory
#
# The main idea:
#
#     hidden state from Qwen
#         ↓
#     router creates search query
#         ↓
#     query compares against memory keys
#         ↓
#     top-k chooses best memory slots
#         ↓
#     value table returns memory vectors
#         ↓
#     gate controls memory strength
#         ↓
#     memory vector is added back into Qwen hidden state
#
# Very important:
#     The memory is NOT inserted as text.
#     The memory is inserted as vectors inside the model's hidden state.


import os
import math
from pathlib import Path
from dataclasses import dataclass, asdict

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
HF_HOME_DIR = MODELS_DIR / "hf_home"
HF_HUB_CACHE_DIR = MODELS_DIR

MODELS_DIR.mkdir(parents=True, exist_ok=True)
HF_HOME_DIR.mkdir(parents=True, exist_ok=True)
HF_HUB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_HOME_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_CACHE_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
#
# This small class stores the settings for the memory experiment.
#
# A dataclass is just a clean way to group related settings.
# Instead of passing 5 separate variables everywhere, we pass one config object.
#
# Example:
#
#     config = MemoryConfig(
#         model_name="Qwen/Qwen2.5-0.5B",
#         insert_layer=8,
#         num_slots=20_000,
#         key_dim=128,
#         top_k=4,
#     )
#
# Then other classes can read:
#
#     config.model_name
#     config.insert_layer
#     config.num_slots
#     etc.


@dataclass
class MemoryConfig:
    # Hugging Face model name.
    #
    # This is the small Qwen model we use as the frozen base model.
    model_name: str = "Qwen/Qwen2.5-0.5B"

    # Which transformer layer gets the memory injection.
    #
    # Qwen2.5-0.5B has many transformer layers.
    # We start by inserting memory after layer 8.
    #
    # Layer index starts at 0:
    #     layer 0
    #     layer 1
    #     ...
    #     layer 8
    #
    # This is NOT a law.
    # It is just a sane starting point for testing.
    insert_layer: int = 8

    # Number of memory rows.
    #
    # Think of this as:
    #     20,000 memory drawers
    #
    # Each drawer contains one vector.
    #
    # For the first prototype, keep this small.
    # Do not jump to millions immediately unless you enjoy pain.
    num_slots: int = 20_000

    # Size of the key/query vectors used for memory search.
    #
    # The Qwen hidden state may be much bigger, for example 896.
    # But memory search does not need to happen in full hidden size.
    #
    # So the router converts:
    #
    #     hidden vector size d_model
    #         ↓
    #     search query size key_dim
    #
    # Smaller key_dim = cheaper search.
    key_dim: int = 128

    # How many memory slots to retrieve per token.
    #
    # top_k = 4 means:
    #     for each token, find the 4 best matching memory slots
    #
    # Why not 1?
    #     top-1 is brittle.
    #     If the router picks the wrong slot, the model gets bad memory.
    #
    # top-4 lets the model blend a few likely memory vectors.
    top_k: int = 4


# ---------------------------------------------------------------------
# TrainableMemory
# ---------------------------------------------------------------------
#
# This is the actual memory module.
#
# It receives hidden states from Qwen:
#
#     h: [batch, sequence, d_model]
#
# Then it returns a memory update:
#
#     delta: [batch, sequence, d_model]
#
# Later we add:
#
#     h_new = h + delta
#
# That is the memory injection.


class TrainableMemory(nn.Module):
    """
    Simple flat memory.

    This version does dense search:

        scores = q @ keys.T

    Meaning:
        compare every query against every memory key.

    This is fine for early experiments:
        20k slots
        50k slots
        maybe 100k slots

    This is NOT fine for billion-slot memory.

    Why?
        Because comparing every token to every memory slot becomes huge.

    For billion-slot memory, later you need something smarter:
        product-key memory
        approximate nearest neighbor search
        hashing
        sharding
        etc.

    But for now, do the dumb simple thing.
    First prove the idea works.
    Then scale.
    """

    def __init__(
        self,
        d_model: int,
        num_slots: int,
        key_dim: int,
        top_k: int,
    ):
        # This initializes nn.Module.
        #
        # Without this, PyTorch will not properly track submodules
        # and trainable parameters.
        super().__init__()

        # Save basic shape/settings on the object.
        #
        # d_model:
        #     hidden size of the base LLM
        #
        # num_slots:
        #     number of memory rows
        #
        # key_dim:
        #     size of router query and memory key vectors
        #
        # top_k:
        #     number of memory rows fetched per token
        self.d_model = d_model
        self.num_slots = num_slots
        self.key_dim = key_dim
        self.top_k = top_k

        # -----------------------------------------------------------------
        # Router
        # -----------------------------------------------------------------
        #
        # The router is a small neural network.
        #
        # Its job:
        #     look at Qwen's hidden state h
        #     produce a memory search query q
        #
        # In plain English:
        #
        #     h = "what the model is currently thinking"
        #     q = "what memory should I search for?"
        #
        # Shape:
        #     h: [B, T, d_model]
        #     q: [B, T, key_dim]
        #
        # B = batch size
        # T = sequence length
        #
        # Example:
        #     h: [8, 40, 896]
        #     q: [8, 40, 128]
        #
        self.router = nn.Sequential(
            # LayerNorm makes the hidden vector scale more stable.
            #
            # Why this matters:
            #     raw hidden states may have weird scale
            #     routing becomes unstable if values are too large or tiny
            #
            # LayerNorm says:
            #     normalize before routing
            nn.LayerNorm(d_model),

            # Linear layer maps Qwen hidden size to search key size.
            #
            # Example:
            #     896 dimensions -> 128 dimensions
            #
            # This makes memory search cheaper.
            nn.Linear(d_model, key_dim),

            # GELU is a nonlinearity.
            #
            # Without a nonlinearity, the router is mostly just a plain
            # linear projection.
            #
            # With GELU, the router can learn more flexible patterns.
            nn.GELU(),

            # Another linear layer to refine the query.
            #
            # Shape stays:
            #     key_dim -> key_dim
            nn.Linear(key_dim, key_dim),
        )

        # -----------------------------------------------------------------
        # Memory keys
        # -----------------------------------------------------------------
        #
        # Keys are address vectors.
        #
        # Each memory slot has:
        #     one key vector
        #     one value vector
        #
        # The key is used to FIND the memory slot.
        # The value is what gets INJECTED into the model.
        #
        # Shape:
        #     keys: [num_slots, key_dim]
        #
        # Example:
        #     [20_000, 128]
        #
        self.keys = nn.Parameter(
            # Random key initialization.
            #
            # torch.randn gives random values.
            #
            # Dividing by sqrt(key_dim) keeps the starting scale reasonable.
            # If the values start too large, similarity scores can explode.
            torch.randn(num_slots, key_dim) / math.sqrt(key_dim)
        )

        # -----------------------------------------------------------------
        # Memory values
        # -----------------------------------------------------------------
        #
        # This is the actual memory table.
        #
        # nn.Embedding is a trainable lookup table.
        #
        # If you give it IDs:
        #
        #     ids = [10, 25, 999]
        #
        # it returns rows:
        #
        #     values[10]
        #     values[25]
        #     values[999]
        #
        # Shape:
        #     values.weight: [num_slots, d_model]
        #
        # Example:
        #     [20_000, 896]
        #
        # Each row has the same size as Qwen's hidden state because we want
        # to add memory directly into Qwen's hidden stream.
        #
        # sparse=True:
        #     only selected rows get sparse gradients.
        #
        # This matters because in each batch we only retrieve a few rows.
        # Updating all 20,000 rows every step would be wasteful.
        self.values = nn.Embedding(num_slots, d_model, sparse=True)

        # Initialize memory values with small random numbers.
        #
        # Why small?
        #     at the start, memory is garbage
        #     if garbage memory has large magnitude, it ruins Qwen's hidden state
        #
        # Starting small makes memory quiet at first.
        nn.init.normal_(self.values.weight, mean=0.0, std=0.02)

        # -----------------------------------------------------------------
        # Value projection
        # -----------------------------------------------------------------
        #
        # After retrieving memory values, we pass them through this projection.
        #
        # Why?
        #     The raw memory vector may not be in the exact "language"
        #     Qwen expects in its hidden state.
        #
        # value_proj learns how to convert memory vectors into useful hidden
        # state updates.
        #
        # Shape:
        #     [d_model] -> [d_model]
        #
        # bias=False:
        #     keep it simple for now
        self.value_proj = nn.Linear(d_model, d_model, bias=False)

        # -----------------------------------------------------------------
        # Gate
        # -----------------------------------------------------------------
        #
        # The gate is a learned "memory volume knob".
        #
        # It outputs a number between 0 and 1 for each token.
        #
        #     gate near 0:
        #         ignore memory
        #
        #     gate near 1:
        #         strongly use memory
        #
        # Why do we need this?
        #     Early in training, memory is mostly random.
        #     If we always inject memory at full strength, the model gets noisy.
        #
        # The gate lets the model learn:
        #     "use memory here"
        #     "do not use memory here"
        #
        # Shape:
        #     input:  [B, T, d_model]
        #     output: [B, T, 1]
        #
        self.gate = nn.Sequential(
            # Normalize hidden state before gate decision.
            nn.LayerNorm(d_model),

            # Produce one scalar per token.
            nn.Linear(d_model, 1),

            # Squash scalar into roughly 0 to 1.
            #
            # This makes it behave like a volume knob.
            nn.Sigmoid(),
        )

        # -----------------------------------------------------------------
        # Debug values
        # -----------------------------------------------------------------
        #
        # These are not used for training.
        # They are just printed to help you see if the memory is alive.
        #
        # last_unique_ids:
        #     how many different memory slots were used in the latest batch
        #
        # last_gate_mean:
        #     average gate strength in the latest batch
        #
        # Bad signs:
        #     unique ids = 1 or 2 forever
        #     gate mean = 0.0000 forever
        #
        # That means the memory system is probably collapsed or ignored.
        self.last_unique_ids = 0
        self.last_gate_mean = 0.0
        self.enabled = True

    def set_enabled(self, enabled: bool):
        self.enabled = bool(enabled)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Run memory lookup and return a hidden-state update.

        Input:
            h: [batch, sequence, d_model]

        Output:
            delta: [batch, sequence, d_model]

        Important:
            This function does NOT directly modify h.

            It returns the memory update.

            The wrapper later does:

                h = h + self.memory(h)
        """

        if not self.enabled:
            return torch.zeros_like(h)

        # -----------------------------------------------------------------
        # 1. Convert hidden state to float32 for stable memory math
        # -----------------------------------------------------------------
        #
        # h may be fp16/bfloat16 in a faster setup.
        #
        # For this prototype, using fp32 inside the memory module is safer.
        # Search scores and softmax can get numerically annoying.
        #
        # Yes, this is slower.
        # Correct first, fast later.
        h_float = h.float()

        # -----------------------------------------------------------------
        # 2. Router creates query q
        # -----------------------------------------------------------------
        #
        # h_float:
        #     [B, T, d_model]
        #
        # q:
        #     [B, T, key_dim]
        #
        # Each token gets its own memory search query.
        q = self.router(h_float)

        # Normalize q so its vector length is 1.
        #
        # This makes similarity search depend mostly on direction,
        # not raw magnitude.
        #
        # Without this, the router could cheat by making queries huge.
        q = F.normalize(q, dim=-1)

        # -----------------------------------------------------------------
        # 3. Normalize memory keys
        # -----------------------------------------------------------------
        #
        # keys:
        #     [num_slots, key_dim]
        #
        # Again, normalize so score is roughly cosine similarity.
        keys = F.normalize(self.keys.float(), dim=-1)

        # -----------------------------------------------------------------
        # 4. Compare every query with every key
        # -----------------------------------------------------------------
        #
        # scores = q @ keys.T
        #
        # This line uses einsum notation:
        #
        #     q:    b t d
        #     keys: n d
        #     out:  b t n
        #
        # Meaning:
        #     for every batch item b
        #     for every token t
        #     compare query vector against every memory key n
        #
        # Shape:
        #     scores: [B, T, num_slots]
        #
        # Example:
        #     [8, 40, 20_000]
        #
        # This is the dumb dense search.
        # Fine for prototype.
        # Not fine for billion-slot memory.
        scores = torch.einsum("btd,nd->btn", q, keys)

        # -----------------------------------------------------------------
        # 5. Pick top-k memory slots
        # -----------------------------------------------------------------
        #
        # top_k means:
        #     choose the best k memory slots
        #
        # If top_k = 4, then for every token we keep only the 4 highest
        # scoring memory slots.
        #
        # top_scores:
        #     the best similarity scores
        #
        # top_ids:
        #     the row numbers of the best memory slots
        #
        # Shapes:
        #     top_scores: [B, T, top_k]
        #     top_ids:    [B, T, top_k]
        #
        # Example for one token:
        #     top_ids = [928, 17, 5102, 44]
        #
        # That means:
        #     fetch memory rows 928, 17, 5102, 44
        #
        # Important:
        #     top_ids are integers.
        #     The IDs themselves do not carry gradients.
        #
        # But the selected values and selected scores do carry gradients.
        top_scores, top_ids = torch.topk(scores, self.top_k, dim=-1)

        # -----------------------------------------------------------------
        # 6. Convert top-k scores into mixing weights
        # -----------------------------------------------------------------
        #
        # Softmax turns scores into percentages that sum to 1.
        #
        # Example:
        #     top_scores = [8.0, 7.0, 2.0, 1.0]
        #     weights    = [0.72, 0.26, 0.01, 0.01]
        #
        # This means:
        #     memory slot 1 matters most
        #     memory slot 2 matters some
        #     the rest barely matter
        #
        # Shape:
        #     weights: [B, T, top_k]
        weights = F.softmax(top_scores, dim=-1)

        # -----------------------------------------------------------------
        # 7. Fetch memory value vectors
        # -----------------------------------------------------------------
        #
        # self.values is an nn.Embedding table.
        #
        # We pass integer row IDs:
        #     top_ids: [B, T, top_k]
        #
        # It returns memory vectors:
        #     vals: [B, T, top_k, d_model]
        #
        # Example:
        #     top_ids shape = [8, 40, 4]
        #     vals shape    = [8, 40, 4, 896]
        #
        # This is the actual table lookup.
        vals = self.values(top_ids)

        # -----------------------------------------------------------------
        # 8. Mix the top-k memory vectors into one vector
        # -----------------------------------------------------------------
        #
        # We do a weighted sum:
        #
        #     mixed = w1*v1 + w2*v2 + w3*v3 + w4*v4
        #
        # weights shape:
        #     [B, T, top_k]
        #
        # vals shape:
        #     [B, T, top_k, d_model]
        #
        # weights.unsqueeze(-1) changes:
        #     [B, T, top_k]
        # into:
        #     [B, T, top_k, 1]
        #
        # That lets PyTorch multiply each full vector by one scalar weight.
        #
        # Then sum over dim=2, which is the top_k dimension.
        #
        # Result:
        #     mixed: [B, T, d_model]
        mixed = torch.sum(vals * weights.unsqueeze(-1), dim=2)

        # -----------------------------------------------------------------
        # 9. Project the mixed memory vector
        # -----------------------------------------------------------------
        #
        # This learns how to transform raw memory into something that fits
        # Qwen's hidden state.
        #
        # Shape stays:
        #     [B, T, d_model]
        #
        # We call it delta because it is the update we will add to h.
        delta = self.value_proj(mixed)

        # -----------------------------------------------------------------
        # 10. Compute the memory gate
        # -----------------------------------------------------------------
        #
        # The gate looks at the original hidden state and decides how much
        # memory to allow in.
        #
        # Shape:
        #     gate: [B, T, 1]
        #
        # Example:
        #     gate = 0.0 means ignore memory
        #     gate = 0.5 means half strength
        #     gate = 1.0 means full strength
        gate = self.gate(h_float)

        # -----------------------------------------------------------------
        # 11. Apply the gate
        # -----------------------------------------------------------------
        #
        # This is the memory volume knob in action.
        #
        # If gate is tiny:
        #     delta becomes tiny
        #
        # If gate is large:
        #     delta stays strong
        #
        # Shape:
        #     gate:  [B, T, 1]
        #     delta: [B, T, d_model]
        #
        # Broadcasting automatically applies the one gate value across all
        # d_model dimensions for that token.
        delta = gate * delta

        # -----------------------------------------------------------------
        # 12. Save debug stats
        # -----------------------------------------------------------------
        #
        # We do this with torch.no_grad() because these numbers are only
        # for printing/debugging.
        #
        # They should not become part of the training graph.
        with torch.no_grad():
            # Count how many different memory slots were used.
            #
            # If this number is always tiny, the router collapsed.
            self.last_unique_ids = int(top_ids.unique().numel())

            # Average gate value.
            #
            # If this is always near zero, the model is ignoring memory.
            self.last_gate_mean = float(gate.mean().detach().cpu())

        # -----------------------------------------------------------------
        # 13. Return memory update
        # -----------------------------------------------------------------
        #
        # Convert delta back to the dtype of h.
        #
        # This prevents dtype mismatch when we later do:
        #
        #     h = h + delta
        return delta.to(dtype=h.dtype)


# ---------------------------------------------------------------------
# MemoryInjectedDecoderLayer
# ---------------------------------------------------------------------
#
# This wraps one existing transformer layer.
#
# Original Qwen layer:
#
#     output = layer(input)
#
# Our wrapped version:
#
#     output = original_layer(input)
#     h = output hidden states
#     h = h + memory(h)
#     return modified output
#
# This lets us inject memory without rewriting Qwen's source code.


class MemoryInjectedDecoderLayer(nn.Module):
    """
    Wrap one transformer decoder layer and inject memory after it.

    Original:
        h = layer(h)

    New:
        h = layer(h)
        h = h + memory(h)

    This means:
        Qwen thinks normally up to this layer,
        then memory nudges the hidden state,
        then the remaining Qwen layers continue.
    """

    def __init__(self, original_layer: nn.Module, memory: TrainableMemory):
        super().__init__()

        # Store the real Qwen layer we are wrapping.
        self.original_layer = original_layer

        # Store the memory module.
        self.memory = memory

    def forward(self, *args, **kwargs):
        # Run the original transformer layer exactly as Hugging Face wrote it.
        #
        # We use *args and **kwargs because decoder layers receive many things:
        #     hidden states
        #     attention masks
        #     position ids
        #     cache
        #     etc.
        #
        # We do not want to manually reimplement that signature.
        output = self.original_layer(*args, **kwargs)

        # Hugging Face decoder layers often return a tuple.
        #
        # Usually:
        #     output[0] = hidden states
        #     output[1:] = extra things like attention weights or cache
        #
        # We only modify output[0].
        # Everything else is preserved.
        if isinstance(output, tuple):
            # Extract hidden states.
            h = output[0]

            # This is the actual injection line.
            #
            # self.memory(h) returns delta.
            #
            # Then:
            #     h_new = h + delta
            #
            # This is a residual-style update.
            h = h + self.memory(h)

            # Return the modified hidden state plus all original extra outputs.
            return (h,) + output[1:]

        # Fallback path.
        #
        # Some modules return just a tensor instead of a tuple.
        # If that happens, add memory directly.
        return output + self.memory(output)


# ---------------------------------------------------------------------
# MemoryAugmentedLM
# ---------------------------------------------------------------------
#
# This class:
#     1. loads Qwen
#     2. freezes Qwen
#     3. creates memory
#     4. inserts memory after one transformer layer
#     5. exposes forward() just like a normal language model


class MemoryAugmentedLM(nn.Module):
    def __init__(self, config: MemoryConfig):
        super().__init__()

        # Save the config so we can write it into checkpoints later.
        self.config_obj = config

        # -----------------------------------------------------------------
        # 1. Load pretrained base model
        # -----------------------------------------------------------------
        #
        # AutoModelForCausalLM loads a next-token prediction model.
        #
        # "Causal LM" means:
        #     given previous tokens, predict the next token.
        #
        # from_pretrained downloads or loads the model weights.
        #
        # torch_dtype=torch.float32:
        #     simple and stable for the first prototype
        #
        # device_map=None:
        #     do not let Hugging Face automatically split the model
        #     across devices
        #
        # We move the model later with:
        #     model.to(device)
        self.base = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            cache_dir=str(HF_HUB_CACHE_DIR),
            torch_dtype=torch.float32,
            device_map=None,
        )

        # -----------------------------------------------------------------
        # 2. Freeze the whole base model
        # -----------------------------------------------------------------
        #
        # This is the whole research point:
        #
        #     Qwen does not train.
        #     Only the memory system trains.
        #
        # requires_grad=False means PyTorch will not compute gradients for
        # these parameters.
        #
        # If you forget this, Qwen will fine-tune and your experiment becomes
        # muddy because you will not know whether memory helped or Qwen changed.
        for p in self.base.parameters():
            p.requires_grad = False

        # -----------------------------------------------------------------
        # 3. Turn off cache
        # -----------------------------------------------------------------
        #
        # Transformer generation often uses key-value cache for speed.
        #
        # For training this memory-injected model, cache can complicate things.
        #
        # Keep it off for the prototype.
        self.base.config.use_cache = False

        # -----------------------------------------------------------------
        # 4. Read the hidden size from Qwen
        # -----------------------------------------------------------------
        #
        # This is the width of Qwen's internal hidden vectors.
        #
        # The memory values must match this size because we add memory into
        # hidden states.
        #
        # If hidden states are [B, T, 896], then memory delta must also be
        # [B, T, 896].
        d_model = self.base.config.hidden_size

        # -----------------------------------------------------------------
        # 5. Create the trainable memory system
        # -----------------------------------------------------------------
        #
        # This memory object contains:
        #     router
        #     keys
        #     values
        #     projection
        #     gate
        self.memory = TrainableMemory(
            d_model=d_model,
            num_slots=config.num_slots,
            key_dim=config.key_dim,
            top_k=config.top_k,
        )

        # -----------------------------------------------------------------
        # 6. Find transformer layers inside Qwen
        # -----------------------------------------------------------------
        #
        # Qwen/Llama-style Hugging Face models usually expose layers here:
        #
        #     self.base.model.layers
        #
        # That is a stack/list of decoder layers.
        #
        # Example:
        #     layers[0]
        #     layers[1]
        #     ...
        #     layers[23]
        layers = self.base.model.layers

        # Validate the requested insertion layer.
        #
        # If model has 24 layers, valid layer indices are:
        #     0 through 23
        #
        # Crash early if the user asks for a nonexistent layer.
        if config.insert_layer < 0 or config.insert_layer >= len(layers):
            raise ValueError(
                f"insert_layer={config.insert_layer} is invalid. "
                f"Model has {len(layers)} layers."
            )

        # -----------------------------------------------------------------
        # 7. Replace one Qwen layer with a wrapped memory-injected layer
        # -----------------------------------------------------------------
        #
        # Save original layer.
        original_layer = layers[config.insert_layer]

        # Replace:
        #
        #     normal Qwen layer
        #
        # with:
        #
        #     Qwen layer + memory injection
        #
        # After this, whenever the base model runs through this layer,
        # memory is automatically injected.
        layers[config.insert_layer] = MemoryInjectedDecoderLayer(
            original_layer=original_layer,
            memory=self.memory,
        )

    def forward(self, **kwargs):
        # Always force cache off during training/forward.
        #
        # This avoids cache behavior interfering with the memory injection.
        kwargs["use_cache"] = False

        # Forward everything into the base model.
        #
        # Since we replaced one internal layer, the base model now includes
        # memory injection automatically.
        return self.base(**kwargs)

    def save_memory(self, path: str):
        # Save only the memory system plus small metadata.
        #
        # We do not save the whole Qwen model here because Qwen can be loaded
        # again from Hugging Face.
        #
        # memory_state contains:
        #     router weights
        #     keys
        #     values
        #     value projection
        #     gate
        #
        payload = {
            "config": asdict(self.config_obj),
            "d_model": self.base.config.hidden_size,
            "memory_state": self.memory.state_dict(),
        }

        # torch.save writes the checkpoint to disk.
        torch.save(payload, path)

    def export_values_fp16(self, path: str):
        """
        Save only the value table as raw fp16.

        Why?
            Later, during inference, we may not want the huge value table
            inside GPU VRAM.

        Instead:
            save values as a raw binary file,
            memory-map it from disk,
            fetch only selected rows,
            copy selected rows to GPU.

        This function prepares that raw value file.
        """

        # self.memory.values.weight:
        #     full trainable value table
        #
        # detach():
        #     remove from autograd graph
        #
        # cpu():
        #     move to CPU before saving
        #
        # half():
        #     convert to fp16 to reduce disk size
        #
        # contiguous():
        #     make sure data is laid out cleanly in memory
        values = self.memory.values.weight.detach().cpu().half().contiguous()

        # Write raw fp16 numbers to disk.
        #
        # This is not a normal PyTorch checkpoint.
        # It is just the raw matrix data.
        values.numpy().tofile(path)


# ---------------------------------------------------------------------
# DiskValueTable
# ---------------------------------------------------------------------
#
# This is for later inference experiments.
#
# During training:
#     use nn.Embedding in RAM/VRAM
#
# During disk-backed inference:
#     store the value table as a file
#     open it with torch.from_file
#     fetch selected rows only
#
# Important:
#     torch.from_file creates a CPU tensor backed by a memory-mapped file.
#     It is not a CUDA tensor.
#
# So the inference path is:
#
#     disk-backed CPU tensor
#         ↓
#     selected rows loaded/fetched
#         ↓
#     selected rows copied to GPU
#         ↓
#     memory injected into hidden state


class DiskValueTable:
    """
    Simple disk-backed value table.

    This is NOT used in training.

    It shows how trained memory values can live outside GPU VRAM later.

    Table shape:
        [num_slots, value_dim]

    File layout:
        raw fp16 values written row by row
    """

    def __init__(self, path: str, num_slots: int, value_dim: int):
        # Path to raw fp16 value file.
        self.path = path

        # Number of rows in the memory table.
        self.num_slots = num_slots

        # Width of each row.
        #
        # This should match d_model.
        self.value_dim = value_dim

        # Total number of fp16 values in the file.
        #
        # Example:
        #     num_slots = 20_000
        #     value_dim = 896
        #
        #     total_values = 17,920,000
        total_values = num_slots * value_dim

        # Open the raw binary file as a CPU tensor.
        #
        # torch.from_file gives a tensor whose storage is backed by a file.
        #
        # shared=False:
        #     changes to this tensor are not written back to the file
        #
        # dtype=torch.float16:
        #     because export_values_fp16 saved fp16 values
        #
        # size=total_values:
        #     how many fp16 numbers to read/map
        #
        # view(num_slots, value_dim):
        #     reshape flat file into a 2D table
        #
        # Result:
        #     self.table: [num_slots, value_dim]
        self.table = torch.from_file(
            path,
            shared=False,
            size=total_values,
            dtype=torch.float16,
        ).view(num_slots, value_dim)

    def lookup(self, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Fetch rows from the disk-backed value table.

        Input:
            ids:
                tensor of memory row IDs

                usual shape:
                    [B, T, top_k]

            device:
                where returned values should go

                usually:
                    cuda
                or:
                    cpu

        Output:
            values:
                [*ids.shape, value_dim]

                example:
                    ids shape    = [8, 40, 4]
                    output shape = [8, 40, 4, 896]
        """

        # Remember the original ID shape.
        #
        # Example:
        #     [B, T, top_k]
        original_shape = ids.shape

        # Move IDs to CPU because the disk-backed table is a CPU tensor.
        #
        # detach():
        #     no gradients needed for IDs
        #
        # to("cpu"):
        #     lookup happens on CPU
        #
        # reshape(-1):
        #     flatten all IDs into one long list
        #
        # Example:
        #     [8, 40, 4] -> [1280]
        ids_cpu = ids.detach().to("cpu").reshape(-1)

        # Fetch rows from the table.
        #
        # vals_cpu shape after this:
        #     [number_of_flat_ids, value_dim]
        vals_cpu = self.table[ids_cpu]

        # Restore the original leading dimensions.
        #
        # If ids were:
        #     [B, T, top_k]
        #
        # output becomes:
        #     [B, T, top_k, value_dim]
        vals_cpu = vals_cpu.view(*original_shape, self.value_dim)

        # Move selected rows to the requested device.
        #
        # If the LLM runs on GPU, this is where values move:
        #
        #     CPU/disk-backed tensor -> GPU VRAM
        #
        # Only selected rows move.
        # Not the whole table.
        return vals_cpu.to(device=device)