"""Synthetic data generation for leet-megatron."""

import torch
from torch.utils.data import Dataset


class SyntheticDataset(Dataset):
    """Dataset that yields random token sequences.

    Useful for testing the training loop without real data.
    Shape convention: [seq_len, batch] (matching Megatron-LM).
    """

    def __init__(self, seq_length: int, vocab_size: int, num_samples: int = 1000):
        self.seq_length = seq_length
        self.vocab_size = vocab_size
        self.num_samples = num_samples
        self.data = torch.randint(
            0, vocab_size, (num_samples, seq_length), dtype=torch.long
        )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        tokens = self.data[idx]  # [seq_length]
        input_ids = tokens[:-1].clone()
        labels = tokens[1:].clone()
        return input_ids, labels


def get_random_batch(
    batch_size: int,
    seq_length: int,
    vocab_size: int,
    device: torch.device = torch.device("cpu"),
):
    """Generate a random batch (input_ids, labels) with shape [seq_len, batch].

    This is even simpler than SyntheticDataset — no Dataset abstraction,
    just raw random tensors. Useful for quick smoke tests.
    """
    # Shape: [seq_len, batch] to match Megatron-LM convention
    tokens = torch.randint(0, vocab_size, (seq_length, batch_size), device=device)
    input_ids = tokens[:-1, :].contiguous()
    labels = tokens[1:, :].contiguous()
    return input_ids, labels
