import torch
from torch.optim import AdamW, SparseAdam


def split_params(model) -> tuple[list, list]:
    """Return (dense_params, sparse_params) based on parameter names."""
    dense, sparse = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "memory.values.weight" in name:
            sparse.append(p)
        else:
            dense.append(p)
    return dense, sparse


def build_optimizers(
    model,
    lr_dense: float,
    lr_sparse: float,
) -> tuple[AdamW, SparseAdam]:
    dense_params, sparse_params = split_params(model)
    opt_dense = AdamW(dense_params, lr=lr_dense)
    opt_sparse = SparseAdam(sparse_params, lr=lr_sparse)
    return opt_dense, opt_sparse
