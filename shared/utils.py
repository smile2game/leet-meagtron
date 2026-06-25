"""Shared utilities for leet-megatron."""

import random

import torch


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_rank_0(*args, **kwargs):
    """Print only from rank 0 (or when torch.distributed not initialized)."""
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(*args, **kwargs)


def get_num_params(model: torch.nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_divisible(value: int, divisor: int, name: str = "value") -> int:
    """Ensure value is divisible by divisor, raise if not."""
    if value % divisor != 0:
        raise ValueError(f"{name}={value} must be divisible by {divisor}")
    return value // divisor
