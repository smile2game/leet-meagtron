# Leet-Megatron ⚡

> **学习 Megatron-LM 的最小化复现项目**
>
> 从 NVIDIA Megatron-LM 中提取核心训练并行技术，构建一个可读、可跑、可学的迷你版。

## 愿景

Megatron-LM 是现代大模型训练的基石，但它有 4 万+ 行代码，涵盖了大量的工程细节。
Leet-Megatron 的目标是 **"剥洋葱"**——从零开始，逐层构建 Megatron 的核心能力：

```
单卡训练 → 数据并行 → 张量并行 → 流水线并行 → 序列并行 + MoE
```

每一层都独立可运行，且有对应的学习笔记。

## 分层路线图

### Layer 0 — 基础 Transformer

一个纯 PyTorch 的 GPT-like Transformer 模型，在单 GPU 上训练。

- [ ] GPT-2 规模的 Transformer Block（Attention + FFN）
- [ ] 位置编码（RoPE / ALiBi）
- [ ] AdamW 优化器 + 余弦学习率调度
- [ ] 简单的数据加载器（可生成随机数据或加载文本）
- [ ] 训练循环（前向 + 反向 + 更新）

### Layer 1 — 数据并行 (DP)

- [ ] `torch.nn.parallel.DistributedDataParallel (DDP)` 封装
- [ ] 梯度累积（micro-batches）
- [ ] 日志和指标聚合

### Layer 2 — 张量并行 (TP)

> Megatron 的核心创新之一：将每个 Transformer 层沿 hidden 维度切分。

- [ ] `ColumnParallelLinear` / `RowParallelLinear`
- [ ] `f` 和 `g` 标识（all-reduce 在 forward/backward 的融合）
- [ ] 并行的 LayerNorm + embedding
- [ ] TP 通信组初始化 (`parallel_state.py` 简化版)

### Layer 3 — 流水线并行 (PP)

> 将不同层分配到不同 GPU，实现 1F1B 调度。

- [ ] 模型分片（等分 layers）
- [ ] 1F1B 调度（前向 + 后向交错执行）
- [ ] 微批次（micro-batches）
- [ ] PP 通信组初始化

### Layer 4 — 进阶并行 (SP + EP + MoE)

- [ ] 序列并行（Ring Attention / 上下文并行）
- [ ] 专家并行（MoE 路由 + all-to-all 通信）
- [ ] FP8 / BF16 混合精度训练

## 项目结构

```
leet-megatron/
├── README.md              # 本文件
├── layer0/                # 单卡 Transformer
│   ├── README.md
│   ├── model.py           # Transformer 定义
│   ├── train.py           # 训练循环
│   └── test_layer0.py     # 验证
├── layer1/                # 数据并行
│   ├── README.md
│   └── train_ddp.py
├── layer2/                # 张量并行
│   ├── README.md
│   ├── parallel_linear.py # Column/Row Parallel
│   ├── parallel_state.py  # 通信组（简化版）
│   └── train_tp.py
├── layer3/                # 流水线并行
│   ├── README.md
│   ├── pipeline.py        # 1F1B 调度
│   └── train_pp.py
├── layer4/                # 进阶并行
│   ├── README.md
│   └── train_moe.py
└── shared/                # 各层通用的工具
    ├── utils.py
    ├── data.py
    └── logging.py
```

## 设计原则

1. **可读性优先** — 代码风格简洁，注释充分。不追求极致性能，追求容易理解。
2. **每一层独立可跑** — 即使没有多 GPU，也能通过 `torchrun` 在单机上验证。
3. **与 Megatron-LM 对照** — 每层的 README 标注了对应 Megatron 源码的位置，方便对照学习。
4. **最小依赖** — 只需要 PyTorch + 少量辅助库。不需要 NVIDIA 的 `apex` 或 `transformer-engine`（初期）。

## 前置知识

- Python / PyTorch 基础
- 了解 Transformer 架构（Attention is All You Need）
- 基本的分布式训练概念（进程组、all-reduce）

## 如何使用

```bash
# 克隆后
cd leet-megatron

# 安装依赖
pip install torch>=2.0

# 从 Layer 0 开始
python layer0/train.py

# 多 GPU 版本
torchrun --nproc_per_node=2 layer1/train_ddp.py
```

## 参考资料

- [Megatron-LM: Paper (2019)](https://arxiv.org/abs/1909.08053)
- [Megatron-LM 源码仓库](https://github.com/NVIDIA/Megatron-LM)
- [Reducing Activation Recomputation in Large Transformer Models (2022)](https://arxiv.org/abs/2205.05198)
- [Sequence Parallelism: Long Sequence Training (2023)](https://arxiv.org/abs/2205.05198)
- [Efficient Large-Scale Language Model Training (2021)](https://arxiv.org/abs/2104.04473)

## License

Apache 2.0 — 与 Megatron-LM 保持一致。
