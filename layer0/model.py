"""Layer 0: Single-GPU GPT Model.

A minimal GPT-like Transformer implemented in pure PyTorch.
No parallelism, no fused kernels, no distributed training.

Shape convention: all tensors use [seq_len, batch, hidden] ordering,
matching Megatron-LM's convention throughout.

Corresponds to:
  - megatron/core/transformer/dot_product_attention.py
  - megatron/core/transformer/mlp.py
  - megatron/core/transformer/transformer_block.py
  - megatron/core/models/gpt/gpt_model.py
  - megatron/core/transformer/transformer_config.py
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Configuration ────────────────────────────────────────────────────────────


@dataclass
class GPTConfig:
    """Minimal model configuration.

    Megatron-LM equivalent: megatron/core/transformer/transformer_config.py
    (~2,693 lines). We keep only the essentials.
    """
    vocab_size: int = 50304           # padded for TP divisibility
    hidden_size: int = 128            # transformer hidden dimension
    num_layers: int = 4               # number of transformer blocks
    num_attention_heads: int = 4      # number of attention heads
    seq_length: int = 128             # maximum sequence length
    ffn_hidden_size: int = 512        # 4 * hidden_size (standard GPT ratio)
    layernorm_epsilon: float = 1e-5
    dropout: float = 0.0
    # Activation function
    activation: str = "gelu"          # "gelu" | "relu" | "swiglu"
    # Weight tying
    tie_embeddings: bool = True       # share embedding and lm_head weights


# ─── Building Blocks ──────────────────────────────────────────────────────────


class LayerNorm(nn.Module):
    """RMSNorm — used in modern LLMs instead of standard LayerNorm.

    Megatron-LM equivalent: megatron/core/transformer/torch_norm.py

    RMSNorm: x → x * weight / sqrt(mean(x^2) + eps)
    It's simpler and faster than LayerNorm (no mean subtraction).
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [*, hidden_size]
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return self.weight * x_normed


class Attention(nn.Module):
    """Causal multi-head attention using PyTorch's scaled_dot_product_attention.

    This version uses torch.nn.functional.scaled_dot_product_attention which
    automatically dispatches to FlashAttention (CUDA) or an efficient
    math backend (CPU). It supports a causal mask natively.

    A hand-written attention implementation is available in AttentionManual
    below for educational purposes.

    Megatron-LM equivalent: megatron/core/transformer/dot_product_attention.py
    (271 lines — the pure-PyTorch non-TE kernel).

    Megatron's main attention module (attention.py, 2,112 lines) is much larger
    because it handles: TP communication, context parallelism, TE backends,
    CUDA graphs, inference KV cache, packed sequences, etc.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        assert self.head_dim * self.num_heads == self.hidden_size

        # Combined QKV projection (Megatron also does this)
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [s, b, h]  (seq_len, batch, hidden)
        s, b, h = x.shape

        qkv = self.qkv(x)  # [s, b, 3*h]
        q, k, v = qkv.chunk(3, dim=-1)  # each: [s, b, h]

        # Reshape to [s, b, nh, hd] then [b, nh, s, hd]
        q = q.view(s, b, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)
        k = k.view(s, b, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)
        v = v.view(s, b, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        # is_causal=True creates a upper-triangular mask automatically
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )  # [b, nh, s, hd]

        # Reshape back: [b, nh, s, hd] -> [s, b, h]
        out = out.transpose(1, 2).contiguous().view(s, b, h)
        return self.out_proj(out)


class AttentionManual(nn.Module):
    """Hand-written causal attention — for learning purposes.

    Same as Attention above but implements the attention mechanism manually
    instead of delegating to scaled_dot_product_attention.
    Useful for understanding what FlashAttention does under the hood.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        assert self.head_dim * self.num_heads == self.hidden_size

        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s, b, h = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(s, b, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)
        k = k.view(s, b, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)
        v = v.view(s, b, self.num_heads, self.head_dim).transpose(0, 1).transpose(1, 2)

        # Manual attention: Q @ K^T / sqrt(d_k)
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale  # [b, nh, s, s]

        # Causal mask: upper triangular = -inf
        causal_mask = torch.triu(
            torch.full((s, s), float('-inf'), device=x.device), diagonal=1
        )
        attn = attn + causal_mask

        # Softmax + dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Weighted sum
        out = attn @ v  # [b, nh, s, hd]

        out = out.transpose(1, 2).contiguous().view(s, b, h)
        return self.out_proj(out)


class MLP(nn.Module):
    """Feed-forward network with GeLU activation.

    Standard GPT MLP: Linear(h -> 4h) -> GeLU -> Linear(4h -> h)

    Megatron-LM equivalent: megatron/core/transformer/mlp.py (472 lines).
    Megatron uses SwiGLU by default (ffn_hidden_size * 2/3 for gating).
    We use simple GeLU for clarity.

    In later layers, this MLP is replaced by parallel MLP (TP-aware)
    or MoE MLP (mixture of experts).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.ffn_hidden_size)
        self.fc2 = nn.Linear(config.ffn_hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [s, b, h]
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block.

    Architecture (pre-norm):
        x → norm → attn → + residual → norm → mlp → + residual

    Megatron-LM equivalent: megatron/core/transformer/transformer_block.py
    (797 lines). Megatron's version additionally supports:
    - CUDA graph capture/replay
    - Selective activation recomputation
    - FP8/FP4 quantization
    - Cross-attention (encoder-decoder)
    - MoE layers

    Megatron-LM equivalent (single layer):
    megatron/core/transformer/transformer_layer.py (1,600 lines).
    The Megatron version is a TransformerLayer class that uses ModuleSpec
    to inject different implementations of attention/MLP/norm.
    """

    def __init__(self, config: GPTConfig, use_manual_attn: bool = False):
        super().__init__()
        attn_cls = AttentionManual if use_manual_attn else Attention
        self.norm1 = LayerNorm(config.hidden_size, config.layernorm_epsilon)
        self.attn = attn_cls(config)
        self.norm2 = LayerNorm(config.hidden_size, config.layernorm_epsilon)
        self.mlp = MLP(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm: attention with residual
        residual = x
        x = self.norm1(x)
        x = self.attn(x)
        x = self.dropout(x) + residual

        # Pre-norm: MLP with residual
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = self.dropout(x) + residual
        return x


# ─── GPT Model ────────────────────────────────────────────────────────────────


class GPTModel(nn.Module):
    """GPT Language Model.

    Architecture:
        token_embedding → dropout → [TransformerBlock × N] → final_norm → lm_head

    Megatron-LM equivalent: megatron/core/models/gpt/gpt_model.py
    In Megatron, GPTModel is a PipelineParallel-compatible model that supports:
    - Pipeline pre_process / post_process flags (which stages own embeddings/head)
    - TP + SP communication within each layer
    - Distributed checkpointing (sharded_state_dict)
    - Inference optimization (KV cache, continuous batching)

    Our version strips all of that — just a plain nn.Module.
    """

    def __init__(
        self,
        config: GPTConfig,
        use_manual_attn: bool = False,
    ):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(config, use_manual_attn)
            for _ in range(config.num_layers)
        ])
        self.final_norm = LayerNorm(config.hidden_size, config.layernorm_epsilon)

        # Language model head (predicts next token)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )

        # Weight tying: share embeddings with lm_head
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small normal distribution.

        Megatron-LM uses _initialize_affine_weight_gpu/cpu with specific
        mean/std per layer type. We use a simple uniform scheme.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Forward pass.

        Args:
            input_ids: [seq_len, batch] token IDs.
            labels: [seq_len, batch] target IDs (shifted inside loss).

        Returns:
            If labels provided: (loss, logits)
            Otherwise: logits only
        """
        # Token embeddings: [s, b] -> [s, b, h]
        x = self.token_embedding(input_ids)
        x = self.dropout(x)

        # Transformer blocks
        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)  # [s, b, vocab_size]

        if labels is not None:
            loss = self._compute_loss(logits, labels)
            return loss, logits
        return logits

    def _compute_loss(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute cross-entropy loss.

        In autoregressive language modeling, the model predicts the next token
        at each position. So we shift logits and labels:
        - logits[0:-1] predicts labels[1:]
        - The last logit has no corresponding label

        Megatron-LM equivalent: the loss_func in pretrain_gpt.py
        (forward_step closure). Megatron additionally handles:
        - TP-aware cross-entropy (vocab parallel)
        - Loss masking (ignore padding tokens)
        - NaN/Inf loss detection
        """
        s, b, vs = logits.shape
        # Shift: predict next token
        shift_logits = logits[:-1, :, :].contiguous()
        shift_labels = labels[1:, :].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, vs),
            shift_labels.view(-1),
        )
