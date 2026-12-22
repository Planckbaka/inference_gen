#!/usr/bin/env python3
"""Estimate KV cache memory from model and serving shapes."""

from __future__ import annotations

import argparse


DTYPE_BYTES = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "fp8": 1,
    "int8": 1,
}


def kv_bytes(
    layers: int,
    batch: int,
    seq_len: int,
    kv_heads: int,
    head_dim: int,
    dtype: str,
) -> int:
    return 2 * layers * batch * seq_len * kv_heads * head_dim * DTYPE_BYTES[dtype]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=sorted(DTYPE_BYTES), default="fp16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total = kv_bytes(
        args.layers,
        args.batch,
        args.seq_len,
        args.kv_heads,
        args.head_dim,
        args.dtype,
    )
    print("KV bytes = 2 * layers * batch * seq_len * kv_heads * head_dim * dtype_size")
    print(
        f"layers={args.layers} batch={args.batch} seq_len={args.seq_len} "
        f"kv_heads={args.kv_heads} head_dim={args.head_dim} dtype={args.dtype}"
    )
    print(f"KV cache: {total:,} bytes ({total / 1024**3:.3f} GiB)")
    print("Double seq_len or batch, and the cache doubles. This is why serving is often memory-bound.")


if __name__ == "__main__":
    main()
