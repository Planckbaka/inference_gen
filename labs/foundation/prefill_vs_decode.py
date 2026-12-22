#!/usr/bin/env python3
"""Measure a tiny causal attention prefill versus one decode step on CPU."""

from __future__ import annotations

import time

import torch
from torch import nn
from torch.nn import functional as F


class TinyCausalAttn(nn.Module):
    def __init__(self, hidden: int = 256, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.out = nn.Linear(hidden, hidden, bias=False)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, hidden = x.shape
        x = x.view(batch, seq, self.heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor] | None = None):
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = self._split(q), self._split(k), self._split(v)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        scale = self.head_dim ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        query_len, key_len = scores.shape[-2], scores.shape[-1]
        # Prefill uses a causal mask. Decode has query_len == 1 and may see the full cache.
        if query_len > 1:
            mask = torch.triu(torch.ones(query_len, key_len, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        attended = torch.matmul(weights, v)
        attended = attended.transpose(1, 2).contiguous().view(x.shape)
        return self.out(attended), (k, v)


def timed(fn, warmup: int = 2, rounds: int = 8) -> float:
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(rounds):
        fn()
    return (time.perf_counter() - start) / rounds


def main() -> None:
    torch.manual_seed(0)
    model = TinyCausalAttn().eval()
    batch, prompt, hidden = 1, 256, 256
    prompt_tokens = torch.randn(batch, prompt, hidden)
    next_token = torch.randn(batch, 1, hidden)

    with torch.no_grad():
        _, cache = model(prompt_tokens)

        def prefill():
            model(prompt_tokens)

        def decode():
            model(next_token, cache)

        prefill_s = timed(prefill)
        decode_s = timed(decode)

    print(f"prompt length: {prompt}")
    print(f"prefill avg:   {prefill_s * 1e3:.3f} ms")
    print(f"decode avg:    {decode_s * 1e3:.3f} ms")
    print("Prefill processes the whole prompt. Decode processes one token but reads the KV cache.")
    print("Increase the prompt length and compare how the two times move.")


if __name__ == "__main__":
    main()
