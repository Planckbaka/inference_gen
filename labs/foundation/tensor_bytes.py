#!/usr/bin/env python3
"""Show how shape and dtype decide tensor memory."""

from __future__ import annotations

import torch


def nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def report(name: str, tensor: torch.Tensor) -> None:
    print(
        f"{name:22} shape={tuple(tensor.shape)!s:20} "
        f"dtype={str(tensor.dtype):15} bytes={nbytes(tensor):,}"
    )


def main() -> None:
    batch, seq, hidden = 2, 128, 4096
    fp32 = torch.zeros(batch, seq, hidden, dtype=torch.float32)
    fp16 = torch.zeros(batch, seq, hidden, dtype=torch.float16)
    bf16 = torch.zeros(batch, seq, hidden, dtype=torch.bfloat16)

    print("Same shape, different dtypes")
    report("activations fp32", fp32)
    report("activations fp16", fp16)
    report("activations bf16", bf16)

    weights_fp16 = torch.zeros(hidden, hidden, dtype=torch.float16)
    print("\nOne square weight matrix")
    report("weights fp16", weights_fp16)

    print("\nRule of thumb: bytes = numel * element_size")
    print("Change batch/seq/hidden/dtype and recompute before looking at a real model.")


if __name__ == "__main__":
    main()
