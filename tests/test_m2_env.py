"""M2 T1: PyTorch CPU smoke tests."""

from __future__ import annotations

import torch


def _train_tiny(seed: int) -> list[torch.Tensor]:
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.SiLU(), torch.nn.Linear(16, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    x = torch.randn(64, 4)
    y = torch.randn(64, 3)
    for _ in range(5):
        opt.zero_grad()
        loss = torch.mean((net(x) - y) ** 2)
        loss.backward()
        opt.step()
    return [p.detach().clone() for p in net.parameters()]


def test_m2_env_1_cpu_forward_backward() -> None:
    torch.manual_seed(0)
    net = torch.nn.Linear(4, 3)
    loss = net(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_m2_env_2_deterministic_same_seed_bitwise() -> None:
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        a = _train_tiny(123)
        b = _train_tiny(123)
    finally:
        torch.use_deterministic_algorithms(prev)
    assert all(torch.equal(p, q) for p, q in zip(a, b))
