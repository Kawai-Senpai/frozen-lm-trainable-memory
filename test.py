# test.py
#
# Menu-driven tester for your trained memory-augmented Qwen model.
#
# Run:
#     python test.py
#
# What this does:
#     1. Lists your completed runs
#     2. Loads runs/<run>/checkpoints/memory.pt
#     3. Rebuilds Qwen + memory module
#     4. Lets you ask by fact ID
#     5. Runs seen vs unseen exact-match tests
#
# Important:
#     This model was trained on synthetic facts, not real world knowledge.
#
#     So the correct question style is:
#
#         Question: What is the access code for ENTITY-000042?
#         Answer:
#
#     Do not expect:
#
#         "what is the capital of france?"
#
#     to prove anything about the memory layer.
#
#     That would be testing normal Qwen, not your synthetic memory system.


# ---------------------------------------------------------------------
# Keep Hugging Face cache local to this project folder
# ---------------------------------------------------------------------

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
RUNS_DIR = PROJECT_DIR / "runs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(MODELS_DIR / "hf_home")
os.environ["HF_HUB_CACHE"] = str(MODELS_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(MODELS_DIR / "transformers")


# ---------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------

import csv
import json
import random
import re
from dataclasses import fields

import torch
from transformers import AutoTokenizer

from model_memory import MemoryConfig, MemoryAugmentedLM
from synthetic_data import make_fact, make_examples, build_batch


# ---------------------------------------------------------------------
# Terminal colors
# ---------------------------------------------------------------------


class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"

    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"


def color(text: str, c: str) -> str:
    return f"{c}{text}{C.RESET}"


def print_header(title: str):
    print()
    print(color("=" * 72, C.CYAN))
    print(color(title, C.BOLD + C.CYAN))
    print(color("=" * 72, C.CYAN))


def print_ok(text: str):
    print(color(f"[OK] {text}", C.GREEN))


def print_warn(text: str):
    print(color(f"[WARN] {text}", C.YELLOW))


def print_bad(text: str):
    print(color(f"[BAD] {text}", C.RED))


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------


def ask_int(prompt: str, default: int) -> int:
    while True:
        value = input(color(f"{prompt} [{default}]: ", C.CYAN)).strip()

        if not value:
            return default

        try:
            return int(value)
        except ValueError:
            print_bad("Enter a valid integer.")


def ask_str(prompt: str, default: str = "") -> str:
    value = input(color(f"{prompt} [{default}]: ", C.CYAN)).strip()
    return value if value else default


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def safe_torch_load(path: Path):
    """
    Loads a local checkpoint.

    weights_only=False is used when available because this checkpoint is a
    plain local experiment checkpoint containing config dictionaries and tensors.
    """

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def list_run_dirs() -> list[Path]:
    if not RUNS_DIR.exists():
        return []

    run_dirs = []

    for p in RUNS_DIR.iterdir():
        if not p.is_dir():
            continue

        memory_path = p / "checkpoints" / "memory.pt"

        if memory_path.exists():
            run_dirs.append(p)

    return sorted(run_dirs)


def choose_run_dir() -> Path | None:
    run_dirs = list_run_dirs()

    if not run_dirs:
        print_bad("No trained runs found.")
        print_warn("Expected: runs/<run_name>/checkpoints/memory.pt")
        return None

    print_header("Available trained runs")

    for i, run_dir in enumerate(run_dirs, start=1):
        summary_path = run_dir / "summary.json"

        extra = ""

        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                final_loss = summary.get("loss", {}).get("final")
                gate = summary.get("gate_mean", {}).get("final")
                extra = f" | final_loss={final_loss} gate={gate}"
            except Exception:
                extra = ""

        print(color(f"{i}. {run_dir.name}{extra}", C.WHITE))

    choice = ask_int("Choose run number", len(run_dirs))

    if choice < 1 or choice > len(run_dirs):
        print_bad("Invalid run number.")
        return None

    return run_dirs[choice - 1]


def build_memory_config_from_checkpoint(ckpt: dict) -> MemoryConfig:
    """
    Your MemoryConfig may or may not include cache_dir depending on whether you
    applied the earlier patch. This function handles both cases.
    """

    raw_config = dict(ckpt["config"])

    valid_names = {f.name for f in fields(MemoryConfig)}
    filtered = {k: v for k, v in raw_config.items() if k in valid_names}

    if "cache_dir" in valid_names:
        filtered["cache_dir"] = str(MODELS_DIR)

    return MemoryConfig(**filtered)


def load_trained_model(run_dir: Path):
    memory_path = run_dir / "checkpoints" / "memory.pt"

    if not memory_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {memory_path}")

    print_header("Loading trained memory model")
    print(color(f"Checkpoint: {memory_path}", C.MAGENTA))

    ckpt = safe_torch_load(memory_path)
    config = build_memory_config_from_checkpoint(ckpt)

    device = get_device()
    print(color(f"Device: {device}", C.GREEN if device == "cuda" else C.YELLOW))

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        cache_dir=str(MODELS_DIR),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = MemoryAugmentedLM(config)
    model.memory.load_state_dict(ckpt["memory_state"])

    model.to(device)
    model.eval()

    print_ok("Model loaded")
    print_ok(f"Base model: {config.model_name}")
    print_ok(f"Insert layer: {config.insert_layer}")
    print_ok(f"Memory slots: {config.num_slots}")
    print_ok(f"Top-k: {config.top_k}")

    return model, tokenizer, config, device


# ---------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------


def decode_only_new_text(tokenizer, input_ids, generated_ids) -> str:
    """
    Returns only the newly generated part, not the full prompt.
    """

    input_len = input_ids.shape[-1]
    new_ids = generated_ids[0][input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


@torch.no_grad()
def generate_answer(
    model,
    tokenizer,
    device: str,
    prompt: str,
    max_new_tokens: int = 16,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Important:
    #     We call model.base.generate because the memory wrapper replaced one
    #     internal layer inside model.base.
    #
    # Hugging Face generation uses generate() for text generation. The decoding
    # settings below use greedy decoding, meaning no sampling.
    generated = model.base.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    return decode_only_new_text(tokenizer, inputs["input_ids"], generated)


def normalize_code(text: str, data_mode: str) -> str | None:
    """
    Extracts codes like:
        MANGO-1234
        VIOLET-9999

    Returns None if no code is found.
    """

    if data_mode == "word":
        match = re.search(r"\b[A-Z]+\b", text)
    elif data_mode == "short_code":
        match = re.search(r"\b[A-Z]+-\d{2}\b", text)
    else:
        match = re.search(r"\b[A-Z]+-\d{4}\b", text)

    if not match:
        return None

    return match.group(0).strip()


# ---------------------------------------------------------------------
# Test modes
# ---------------------------------------------------------------------


@torch.no_grad()
def ask_by_fact_id(model, tokenizer, device: str, seed: int, data_mode: str):
    print_header("Ask by synthetic fact ID")

    fact_id = ask_int("Fact ID", 0)
    max_new_tokens = ask_int("Max new tokens", 16)

    fact = make_fact(fact_id, seed=seed, mode=data_mode)

    print()
    print(color("Prompt:", C.BOLD + C.CYAN))
    print(fact["prompt"])

    print()
    print(color("Expected answer:", C.BOLD + C.GREEN))
    print(fact["code"])

    output = generate_answer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=fact["prompt"],
        max_new_tokens=max_new_tokens,
    )

    predicted_code = normalize_code(output, data_mode)

    print()
    print(color("Raw generated text:", C.BOLD + C.YELLOW))
    print(repr(output))

    print()
    print(color("Extracted code:", C.BOLD + C.YELLOW))
    print(predicted_code)

    if predicted_code == fact["code"]:
        print_ok("Exact match")
    else:
        print_bad("Wrong or not exact")

    print()
    print(color("Note:", C.GRAY))
    print("Seen training facts are usually IDs 0 to 9999 for your default run.")
    print("Unseen facts start around ID 10000 or 20000.")


@torch.no_grad()
def custom_prompt(model, tokenizer, device: str):
    print_header("Custom prompt")

    print_warn("This model was trained on synthetic access-code questions.")
    print_warn("Arbitrary natural language questions are not a clean test.")

    prompt = ask_str(
        "Prompt",
        "Question: What is the access code for ENTITY-000042?\nAnswer:",
    )

    max_new_tokens = ask_int("Max new tokens", 32)

    output = generate_answer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )

    print()
    print(color("Generated continuation:", C.BOLD + C.YELLOW))
    print(output)


@torch.no_grad()
def exact_match_eval(
    model,
    tokenizer,
    device: str,
    start_id: int,
    num_facts: int,
    seed: int,
    data_mode: str,
    max_new_tokens: int,
    save_path: Path | None = None,
):
    """
    Generates answers and checks exact code match.

    This is stricter than loss.
    A model can have lower loss but still not produce the exact final code.
    """

    correct = 0
    rows = []

    for i in range(num_facts):
        fact_id = start_id + i
        fact = make_fact(fact_id, seed=seed, mode=data_mode)

        output = generate_answer(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=fact["prompt"],
            max_new_tokens=max_new_tokens,
        )

        predicted = normalize_code(output, data_mode)
        is_correct = predicted == fact["code"]

        if is_correct:
            correct += 1

        rows.append(
            {
                "fact_id": fact_id,
                "entity": fact["entity"],
                "expected": fact["code"],
                "predicted": predicted or "",
                "raw_output": output,
                "correct": int(is_correct),
            }
        )

        status = "OK" if is_correct else "NO"
        print(
            f"{status} fact_id={fact_id} "
            f"expected={fact['code']} predicted={predicted}"
        )

    accuracy = correct / max(1, num_facts)

    print()
    print_header("Exact-match result")
    print(f"Start ID: {start_id}")
    print(f"Num facts: {num_facts}")
    print(f"Correct: {correct}/{num_facts}")
    print(f"Accuracy: {accuracy:.4f}")

    if save_path is not None:
        with save_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "fact_id",
                "entity",
                "expected",
                "predicted",
                "raw_output",
                "correct",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print_ok(f"Saved detailed results: {save_path}")

    return accuracy


@torch.no_grad()
def seen_unseen_eval_menu(model, tokenizer, device: str, run_dir: Path, seed: int, data_mode: str):
    print_header("Seen vs unseen exact-match evaluation")

    train_facts = 100

    config_json_path = run_dir / "config.json"
    if config_json_path.exists():
        try:
            run_config = json.loads(config_json_path.read_text(encoding="utf-8"))
            train_facts = int(run_config.get("train_facts", 100))
        except Exception:
            train_facts = 100

    print(f"This run used {train_facts} synthetic training facts:")
    print(f"  Seen IDs usually:   0 to {train_facts - 1}")
    print("  Unseen IDs can be:  20000 onward")
    print()

    num_facts = ask_int("Number of facts per split", 50)
    max_new_tokens = ask_int("Max new tokens", 16)

    results_dir = run_dir / "test_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print_header("Testing seen facts")
    seen_acc = exact_match_eval(
        model=model,
        tokenizer=tokenizer,
        device=device,
        start_id=0,
        num_facts=num_facts,
        seed=seed,
        data_mode=data_mode,
        max_new_tokens=max_new_tokens,
        save_path=results_dir / "seen_exact_match.csv",
    )

    print_header("Testing unseen facts")
    unseen_acc = exact_match_eval(
        model=model,
        tokenizer=tokenizer,
        device=device,
        start_id=20_000,
        num_facts=num_facts,
        seed=seed,
        data_mode=data_mode,
        max_new_tokens=max_new_tokens,
        save_path=results_dir / "unseen_exact_match.csv",
    )

    summary = {
        "seen_start_id": 0,
        "unseen_start_id": 20_000,
        "num_facts_per_split": num_facts,
        "seen_accuracy": seen_acc,
        "unseen_accuracy": unseen_acc,
        "max_new_tokens": max_new_tokens,
    }

    summary_path = results_dir / "exact_match_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_header("Seen vs unseen summary")
    print(f"Seen accuracy:   {seen_acc:.4f}")
    print(f"Unseen accuracy: {unseen_acc:.4f}")
    print_ok(f"Saved summary: {summary_path}")

    if seen_acc <= unseen_acc:
        print_warn("Seen accuracy is not better than unseen accuracy.")
        print_warn("That means this run has not clearly proven memorization yet.")

    if seen_acc < 0.5:
        print_warn("Seen exact-match accuracy is low.")
        print_warn("Loss dropped, but generation may still not be reliable.")

    if seen_acc > unseen_acc:
        print_ok("Seen accuracy is higher than unseen accuracy. That is the basic signal you wanted.")


@torch.no_grad()
def loss_eval_menu(model, tokenizer, device: str, run_dir: Path, seed: int, data_mode: str):
    print_header("Seen vs unseen loss evaluation")

    num_facts = ask_int("Number of facts per split", 256)
    batch_size = ask_int("Batch size", 8)

    def loss_for_range(start_id: int, memory_enabled: bool):
        model.memory.enabled = memory_enabled
        examples = make_examples(num_facts, offset=start_id, seed=seed, mode=data_mode)
        losses = []

        for i in range(0, len(examples), batch_size):
            batch_examples = examples[i:i + batch_size]

            batch = build_batch(
                tokenizer=tokenizer,
                examples=batch_examples,
                device=device,
            )

            out = model(**batch)
            losses.append(float(out.loss.detach().cpu()))

        return sum(losses) / len(losses)

    seen_with_memory = loss_for_range(0, memory_enabled=True)
    seen_without_memory = loss_for_range(0, memory_enabled=False)

    unseen_with_memory = loss_for_range(20_000, memory_enabled=True)
    unseen_without_memory = loss_for_range(20_000, memory_enabled=False)

    model.memory.enabled = True

    print()
    print("Seen facts:")
    print(f"  with memory:    {seen_with_memory:.4f}")
    print(f"  without memory: {seen_without_memory:.4f}")
    print()
    print("Unseen facts:")
    print(f"  with memory:    {unseen_with_memory:.4f}")
    print(f"  without memory: {unseen_without_memory:.4f}")

    results_dir = run_dir / "test_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    path = results_dir / "loss_eval_memory_on_off.json"
    path.write_text(
        json.dumps(
            {
                "num_facts_per_split": num_facts,
                "batch_size": batch_size,
                "seen_with_memory": seen_with_memory,
                "seen_without_memory": seen_without_memory,
                "unseen_with_memory": unseen_with_memory,
                "unseen_without_memory": unseen_without_memory,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print_ok(f"Saved loss eval summary: {path}")

    if seen_with_memory < seen_without_memory:
        print_ok("Memory improves seen-fact loss.")
    else:
        print_warn("Memory does not improve seen-fact loss. Bad sign.")

    if unseen_with_memory < unseen_without_memory:
        print_warn("Memory also improves unseen facts. Could be generic answer-format learning, not true memory.")

    if seen_with_memory < seen_without_memory and seen_with_memory < unseen_with_memory:
        print_ok("This is the signal you want: memory helps seen facts more than unseen facts.")


def show_random_facts(seed: int, data_mode: str):
    print_header("Show random synthetic facts")

    count = ask_int("How many facts", 10)
    start_id = ask_int("Start ID", 0)

    for i in range(count):
        fact_id = start_id + i
        fact = make_fact(fact_id, seed=seed, mode=data_mode)

        print()
        print(color(f"Fact ID: {fact_id}", C.BOLD + C.CYAN))
        print(f"Entity:   {fact['entity']}")
        print(f"Expected: {fact['code']}")
        print("Prompt:")
        print(fact["prompt"])


# ---------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------


def tester_menu():
    run_dir = choose_run_dir()

    if run_dir is None:
        return

    model, tokenizer, config, device = load_trained_model(run_dir)

    # Your training default seed was 1234.
    # The checkpoint config usually contains it only in config.json, not memory.pt.
    config_json_path = run_dir / "config.json"

    seed = 1234
    data_mode = "short_code"

    if config_json_path.exists():
        try:
            run_config = json.loads(config_json_path.read_text(encoding="utf-8"))
            seed = int(run_config.get("seed", 1234))
            data_mode = run_config.get("data_mode", "short_code")
        except Exception:
            seed = 1234
            data_mode = "short_code"

    while True:
        print_header("Memory Model Tester")

        print(color(f"Loaded run: {run_dir.name}", C.MAGENTA))
        print(color(f"Seed: {seed}", C.MAGENTA))
        print(color(f"Data mode: {data_mode}", C.MAGENTA))
        print()

        print(color("1. Ask by synthetic fact ID", C.GREEN))
        print(color("2. Seen vs unseen exact-match test", C.CYAN))
        print(color("3. Seen vs unseen loss test", C.BLUE))
        print(color("4. Custom prompt", C.YELLOW))
        print(color("5. Show synthetic facts", C.WHITE))
        print(color("0. Exit", C.RED))
        print()

        choice = input(color("Choose option: ", C.BOLD + C.CYAN)).strip()

        if choice == "1":
            ask_by_fact_id(model, tokenizer, device, seed, data_mode)

        elif choice == "2":
            seen_unseen_eval_menu(model, tokenizer, device, run_dir, seed, data_mode)

        elif choice == "3":
            loss_eval_menu(model, tokenizer, device, run_dir, seed, data_mode)

        elif choice == "4":
            custom_prompt(model, tokenizer, device)

        elif choice == "5":
            show_random_facts(seed, data_mode)

        elif choice == "0":
            print_ok("Exiting tester.")
            break

        else:
            print_bad("Invalid choice.")


if __name__ == "__main__":
    tester_menu()