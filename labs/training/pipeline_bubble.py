#!/usr/bin/env python3
"""Estimate pipeline bubble fraction from stages and microbatches."""

from __future__ import annotations

import argparse


def bubble_fraction(stages: int, microbatches: int) -> float:
    if stages < 1 or microbatches < 1:
        raise ValueError("stages and microbatches must be >= 1")
    # Classic GPipe-style fill/drain: (stages - 1) idle slots on each side,
    # relative to the useful stages * microbatches work.
    idle = 2 * (stages - 1)
    useful = stages * microbatches
    return idle / (useful + idle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--microbatches", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frac = bubble_fraction(args.stages, args.microbatches)
    print(f"stages={args.stages} microbatches={args.microbatches}")
    print(f"approx bubble fraction: {frac:.3f}")
    print("More stages increase fill/drain idle time.")
    print("More microbatches amortize that idle time.")
    print("\nSweep:")
    for stages in (2, 4, 8):
        for microbatches in (1, 4, 8, 16):
            value = bubble_fraction(stages, microbatches)
            print(f"  stages={stages:2d} microbatches={microbatches:2d} bubble={value:.3f}")


if __name__ == "__main__":
    main()
