"""Layer 0: Single-GPU training script.

A minimal training loop for GPTModel on synthetic data.
No distributed training, no checkpointing, no evaluation.

Megatron-LM equivalent: pretrain_gpt.py (507 lines) +
megatron/training/training.py (4,500 lines).

The Megatron training loop handles:
  - Pipeline-parallel forward/backward scheduling
  - Distributed optimizer (sharded optimizer states across DP ranks)
  - Checkpoint save/load with async I/O
  - Evaluation on validation/test sets
  - Profiling (PyTorch profiler, NVTX)
  - Fault injection / straggler detection
  - RL/GRPO training
  - CUDA graph capture/replay

We strip ALL of that — just the core loop: forward → backward → step.
"""

import argparse

import torch
import torch.nn as nn

from shared.data import get_random_batch
from shared.utils import print_rank_0, set_seed, get_num_params
from layer0.model import GPTConfig, GPTModel


def train(args):
    set_seed(args.seed)

    # Determine device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print_rank_0(f"Using device: {device}")

    # Model
    config = GPTConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        seq_length=args.seq_length,
        ffn_hidden_size=args.ffn_hidden_size or 4 * args.hidden_size,
        dropout=args.dropout,
    )
    model = GPTModel(config, use_manual_attn=args.manual_attn).to(device)
    print_rank_0(f"Model parameters: {get_num_params(model):,}")
    print_rank_0(f"Model config: {config}")

    # Optimizer & LR scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.lr * 0.1
    )

    # Training loop
    model.train()
    for step in range(1, args.steps + 1):
        # Get batch: [s, b] shape
        input_ids, labels = get_random_batch(
            args.batch_size, args.seq_length, args.vocab_size, device
        )

        # Forward
        loss, logits = model(input_ids, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping (standard practice)
        if args.clip_grad > 0:
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

        optimizer.step()
        scheduler.step()

        # Logging
        if step % args.log_interval == 0:
            lr = scheduler.get_last_lr()[0]
            print_rank_0(
                f"step {step:>4d} | loss {loss.item():>7.4f} | "
                f"lr {lr:.2e} | grad_norm {args.clip_grad:.1e}"
            )

    print_rank_0("Training complete!")
    return loss.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Layer 0: Single-GPU GPT training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")

    # Model config
    parser.add_argument("--vocab-size", type=int, default=50304)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--seq-length", type=int, default=128)
    parser.add_argument("--ffn-hidden-size", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.0)

    # Attention variant
    parser.add_argument(
        "--manual-attn", action="store_true",
        help="Use hand-written attention instead of FlashAttention"
    )

    args = parser.parse_args()
    train(args)
