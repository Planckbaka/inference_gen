#!/usr/bin/env python3
"""Compare a training step with an inference forward on a tiny MLP."""

from __future__ import annotations

import torch
from torch import nn


class TinyMLP(nn.Module):
    def __init__(self, width: int = 1024) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def grad_bytes(model: nn.Module) -> int:
    total = 0
    for param in model.parameters():
        if param.grad is not None:
            total += param.grad.numel() * param.grad.element_size()
    return total


def main() -> None:
    torch.manual_seed(0)
    model = TinyMLP()
    x = torch.randn(32, 1024)
    target = torch.randn(32, 1024)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_out = model(x)
    loss = torch.mean((train_out - target) ** 2)
    loss.backward()
    train_grad_bytes = grad_bytes(model)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        infer_out = model(x)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"parameter bytes:     {param_bytes:,}")
    print(f"train grad bytes:    {train_grad_bytes:,}")
    print(f"train output shape:  {tuple(train_out.shape)}")
    print(f"infer output shape:  {tuple(infer_out.shape)}")
    print(f"infer requires_grad: {infer_out.requires_grad}")
    print("Training keeps gradients and optimizer state. Inference usually does not.")


if __name__ == "__main__":
    main()
