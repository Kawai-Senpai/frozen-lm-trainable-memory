import argparse

import torch

from model_memory import DiskValueTable


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--values_path", type=str, default="checkpoints/memory_values.fp16.bin")
    parser.add_argument("--memory_path", type=str, default="checkpoints/memory.pt")

    args = parser.parse_args()

    ckpt = torch.load(args.memory_path, map_location="cpu")

    num_slots = ckpt["config"]["num_slots"]
    value_dim = ckpt["d_model"]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    table = DiskValueTable(
        path=args.values_path,
        num_slots=num_slots,
        value_dim=value_dim,
    )

    ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    vals = table.lookup(ids, device=torch.device(device))

    print(f"num_slots: {num_slots}")
    print(f"value_dim: {value_dim}")
    print(f"ids shape: {tuple(ids.shape)}")
    print(f"values shape: {tuple(vals.shape)}")
    print(f"values device: {vals.device}")
    print(f"values dtype: {vals.dtype}")


if __name__ == "__main__":
    main()