#!/usr/bin/env python3
"""Show why naive data parallel replicates training state on every rank."""

from __future__ import annotations

import argparse


def gib(num_bytes: float) -> float:
    return num_bytes / 1024**3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params-b", type=float, default=7.0, help="parameter count in billions")
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--dtype-bytes", type=int, default=2, help="bytes per weight/grad element")
    parser.add_argument(
        "--adam-states",
        type=int,
        default=2,
        help="Adam keeps two fp32 states per parameter by default",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = args.params_b * 1e9
    weights = params * args.dtype_bytes
    grads = params * args.dtype_bytes
    optimizer = params * args.adam_states * 4
    per_rank = weights + grads + optimizer
    cluster = per_rank * args.ranks

    print(f"parameters: {args.params_b} B")
    print(f"ranks: {args.ranks}")
    print(f"weights per rank:     {gib(weights):.2f} GiB")
    print(f"gradients per rank:   {gib(grads):.2f} GiB")
    print(f"Adam states per rank: {gib(optimizer):.2f} GiB")
    print(f"replicated total/rank:{gib(per_rank):.2f} GiB")
    print(f"cluster total:        {gib(cluster):.2f} GiB")
    print("Naive DP copies this state onto every rank.")
    print("ZeRO/FSDP shard some or all of these tensors to cut per-rank memory.")
    print("This estimate ignores activations, which also grow with batch and sequence length.")


if __name__ == "__main__":
    main()
