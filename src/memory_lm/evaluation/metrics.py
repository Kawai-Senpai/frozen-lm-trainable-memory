import torch

from ..data.synthetic import make_examples, build_batch


@torch.no_grad()
def evaluate_loss(
    model,
    tokenizer,
    device: str,
    start_id: int,
    num_facts: int,
    seed: int,
    data_mode: str,
    batch_size: int = 8,
    memory_enabled: bool = True,
) -> float:
    """Average cross-entropy loss over `num_facts` facts with memory on or off."""
    model.memory.set_enabled(memory_enabled)
    examples = make_examples(num_facts, offset=start_id, seed=seed, mode=data_mode)

    losses = []
    for i in range(0, len(examples), batch_size):
        batch = build_batch(tokenizer, examples[i:i + batch_size], device=device)
        out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))

    model.memory.set_enabled(True)
    return sum(losses) / max(1, len(losses))
