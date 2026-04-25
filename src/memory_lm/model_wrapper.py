from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from .config import ModelConfig
from .memory import TrainableMemory


class MemoryInjectedDecoderLayer(nn.Module):
    """
    Wraps one transformer decoder layer and adds memory residually after it.

        h = original_layer(h)
        h = h + memory(h)
    """

    def __init__(self, original_layer: nn.Module, memory: TrainableMemory):
        super().__init__()
        self.original_layer = original_layer
        self.memory = memory

    def forward(self, *args, **kwargs):
        output = self.original_layer(*args, **kwargs)

        if isinstance(output, tuple):
            h = output[0]
            h = h + self.memory(h)
            return (h,) + output[1:]

        return output + self.memory(output)


class MemoryAugmentedLM(nn.Module):
    """
    Frozen Qwen base model with a single trainable memory module injected
    after `config.insert_layer`.

    Only memory parameters are trainable; all Qwen weights are frozen.
    """

    def __init__(self, config: ModelConfig, cache_dir: str | None = None):
        super().__init__()
        self.config_obj = config

        self.base = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            cache_dir=cache_dir,
            torch_dtype=torch.float32,
            device_map=None,
        )

        for p in self.base.parameters():
            p.requires_grad = False

        self.base.config.use_cache = False

        d_model = self.base.config.hidden_size

        self.memory = TrainableMemory(
            d_model=d_model,
            num_slots=config.num_slots,
            key_dim=config.key_dim,
            top_k=config.top_k,
        )

        layers = self.base.model.layers

        if not (0 <= config.insert_layer < len(layers)):
            raise ValueError(
                f"insert_layer={config.insert_layer} invalid; "
                f"model has {len(layers)} layers."
            )

        layers[config.insert_layer] = MemoryInjectedDecoderLayer(
            original_layer=layers[config.insert_layer],
            memory=self.memory,
        )

    def forward(self, **kwargs):
        kwargs["use_cache"] = False
        return self.base(**kwargs)

    def save_memory(self, path: str | Path) -> None:
        torch.save(
            {
                "config": asdict(self.config_obj),
                "d_model": self.base.config.hidden_size,
                "memory_state": self.memory.state_dict(),
            },
            path,
        )

    def export_values_fp16(self, path: str | Path) -> None:
        """Write the value table as a raw fp16 binary (for disk-backed inference)."""
        values = self.memory.values.weight.detach().cpu().half().contiguous()
        values.numpy().tofile(path)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        cache_dir: str | None = None,
    ) -> "MemoryAugmentedLM":
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ModelConfig(**{
            k: v for k, v in ckpt["config"].items()
            if k in ModelConfig.__dataclass_fields__
        })
        model = cls(config, cache_dir=cache_dir)
        model.memory.load_state_dict(ckpt["memory_state"])
        return model
