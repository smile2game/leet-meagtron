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

## 训练循环结构

`train.py` 的核心逻辑是一个经典的三段式训练循环，Megatron-LM 完整的 `training.py`（4,500 行）也是同样的骨架，只是包了更多功能在外面：

```
① 初始化
   ├── set_seed()              → 固定随机种子，保证可复现
   ├── GPTConfig() + GPTModel() → 构建模型
   └── optimizer + scheduler   → AdamW + CosineAnnealingLR

② 训练循环（每个 step 重复）
   ├── get_random_batch()      → 生成随机数据 [s, b]
   ├── model(input_ids, labels) → 前向传播，计算 loss
   ├── optimizer.zero_grad()   → 清空梯度
   ├── loss.backward()         → 反向传播，计算梯度
   ├── clip_grad_norm_()       → 梯度裁剪（防止梯度爆炸）
   ├── optimizer.step()        → 更新模型参数
   └── scheduler.step()        → 更新学习率

③ 日志输出
   └── 每 log_interval 步打印 loss / lr / grad_norm
```

**与 Megatron-LM 的对比：** 完整版在 `②` 这里多了：
- Pipeline parallel 的 forward/backward 调度（1F1B）
- Distributed optimizer（优化器状态分片到各 DP rank）
- 异步 checkpoint 保存
- 验证集/测试集评估
- Profiling（NVTX、PyTorch profiler）

但底层的 step 逻辑是一模一样的。

## 可调整的超参数

### 训练参数

| 参数 | 默认值 | 说明 |
|:---|:---:|:---|
| `--steps` | 50 | 训练步数。越多 loss 越低，但随机数据学不到真模式 |
| `--batch-size` | 4 | 每步的 batch size。越大梯度越稳，但消耗内存更多 |
| `--lr` | 3e-4 | 学习率。AdamW 的典型值在 1e-4 ~ 1e-3 之间 |
| `--beta1` / `--beta2` | 0.9 / 0.999 | AdamW 的动量超参，一般不动 |
| `--weight-decay` | 0.1 | 权重衰减（L2 正则化），防止过拟合 |
| `--clip-grad` | 1.0 | 梯度裁剪阈值。0 表示不裁剪 |
| `--log-interval` | 10 | 每隔多少步打印一次日志 |
| `--seed` | 42 | 随机种子，设相同值可复现结果 |
| `--device` | "cpu" | `cpu` 或 `cuda`（如果有 GPU）|

### 模型架构参数

| 参数 | 默认值 | 说明 |
|:---|:---:|:---|
| `--vocab-size` | 50304 | 词表大小。50304 = 50000 + 304 padding，方便后续 TP 均分 |
| `--hidden-size` | 128 | Transformer 隐藏层维度。越大模型能力越强，但更慢 |
| `--num-layers` | 4 | Transformer block 数量。GPT-2 small 是 12 层 |
| `--num-heads` | 4 | 注意力头数。必须能整除 `hidden_size` |
| `--seq-length` | 128 | 序列长度。越长显存消耗越大（注意力 O(n²)） |
| `--ffn-hidden-size` | 512 | FFN 中间层维度。默认 4× `hidden_size` |
| `--dropout` | 0.0 | Dropout 概率。小模型通常不开 |

### 注意力模式

| 参数 | 说明 |
|:---|:---|
| `--manual-attn` | 加上此 flag 则用手写 Attention（`Q@K^T → softmax → @V`），不加则用 PyTorch 的 `scaled_dot_product_attention`（自动调 FlashAttention）|

### 使用示例

```bash
# 最小配置：2层/64 hidden，快速调试
python layer0/train.py --num-layers 2 --hidden-size 64 --num-heads 2 --steps 10

# 增大模型看效果
python layer0/train.py --num-layers 6 --hidden-size 256 --num-heads 8 --steps 100

# 用手写 Attention
python layer0/train.py --manual-attn

# 全自定义
python layer0/train.py \
  --num-layers 8 \
  --hidden-size 512 \
  --num-heads 8 \
  --ffn-hidden-size 2048 \
  --batch-size 8 \
  --lr 1e-4 \
  --steps 200 \
  --log-interval 20
```
