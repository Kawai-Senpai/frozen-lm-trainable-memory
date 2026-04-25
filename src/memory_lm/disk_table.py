import torch


class DiskValueTable:
    """
    Read-only memory-mapped value table backed by a raw fp16 binary file.

    Not used during training. Demonstrates how trained values can live outside
    GPU VRAM during inference -- only selected rows are copied to device.

    File layout: num_slots * value_dim contiguous fp16 values, row-major.
    """

    def __init__(self, path: str, num_slots: int, value_dim: int):
        self.path = path
        self.num_slots = num_slots
        self.value_dim = value_dim

        self.table = torch.from_file(
            path,
            shared=False,
            size=num_slots * value_dim,
            dtype=torch.float16,
        ).view(num_slots, value_dim)

    def lookup(self, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Fetch rows for given IDs and return them on `device`.

        ids:    arbitrary shape [..., k]
        return: [..., k, value_dim]
        """
        original_shape = ids.shape
        ids_cpu = ids.detach().to("cpu").reshape(-1)
        vals = self.table[ids_cpu].view(*original_shape, self.value_dim)
        return vals.to(device=device)
