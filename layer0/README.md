# Layer 0: 单卡 Transformer

> 纯 PyTorch 实现的 GPT-like 模型，在单 GPU/CPU 上训练。**无任何分布式并行**。

## 目标

理解 Megatron 的**模型基础**：Transformer block 结构、维度约定 `[s, b, h]`、训练循环骨架。

这是所有后续并行层的基础。

## Megatron-LM 文件映射

| Leet-Megatron 文件 | Megatron-LM 源码 | 简化掉了什么 |
|:---|:---|:---|
| `model.py` (Attention) | [`megatron/core/transformer/dot_product_attention.py`](../../Megatron-LM/megatron/core/transformer/dot_product_attention.py) (271 行) | TP 通信、fused softmax、packed seq、memory buffers |
| `model.py` (MLP) | [`megatron/core/transformer/mlp.py`](../../Megatron-LM/megatron/core/transformer/mlp.py) (472 行) | TE fusions、MoE 支持、sharded state dict |
| `model.py` (TransformerBlock) | [`megatron/core/transformer/transformer_block.py`](../../Megatron-LM/megatron/core/transformer/transformer_block.py) (797 行) | CUDA graphs、选择性重计算、ModuleSpec |
| `model.py` (GPTModel) | [`megatron/core/models/gpt/gpt_model.py`](../../Megatron-LM/megatron/core/models/gpt/gpt_model.py) | pipeline pre/post_process 标志、TP/SP |
| `train.py` | [`pretrain_gpt.py`](../../Megatron-LM/pretrain_gpt.py) (507 行) + [`megatron/training/training.py`](../../Megatron-LM/megatron/training/training.py) (4,500 行) | checkpoint、evaluation、profiling、RL、MoE |
| Config | [`megatron/core/transformer/transformer_config.py`](../../Megatron-LM/megatron/core/transformer/transformer_config.py) (2,693 行) | 验证逻辑、所有并行配置、精度配置 |

## 维度约定

**`[seq_len, batch, hidden]`** — 与 Megatron-LM 保持一致（而非 PyTorch 默认的 `[batch, seq, hidden]`）。

这很重要：后续做张量并行（TP）时，序列维度在第一维，通信原语沿最后一维（hidden 维度）切分，逻辑最自然。

## 运行

```bash
python layer0/train.py
```

默认配置（4层/128 hidden/4 heads）在 CPU 上约 5-10 秒完成 50 步，loss 应持续下降。

```bash
# 用 GPU（如果有的话）
python layer0/train.py --device cuda

# 自定义配置
python layer0/train.py --num-layers 2 --hidden-size 64 --num-heads 2 --steps 20
```
