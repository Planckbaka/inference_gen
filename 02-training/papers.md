# 训练系统论文

先建立并行和显存图像，再读具体系统。

## 必读

### 1. Megatron-LM

- 论文：Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism
- 链接：https://arxiv.org/abs/1909.08053
- 读的时候盯住：
  - 张量并行怎样切开 MLP 和 attention
  - 哪些地方需要通信
  - 它和单纯数据并行差在哪

### 2. GPipe

- 论文：GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism
- 链接：https://arxiv.org/abs/1811.06965
- 读的时候盯住：
  - microbatch 怎样填流水线
  - bubble 从哪来
  - 它用重新计算激活来省显存

### 3. ZeRO

- 论文：ZeRO: Memory Optimizations Toward Training Trillion Parameter Models
- 链接：https://arxiv.org/abs/1910.02054
- 读的时候盯住：
  - Stage 1/2/3 分别切开了什么
  - 优化器状态为什么往往比权重更占地方
  - 省显存和增加通信之间的交换

## 第二遍再读

### PyTorch FSDP

- 论文：PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel
- 链接：https://arxiv.org/abs/2304.11277
- 适合对照 `frameworks/fsdp.md` 读。看工业实现怎样处理 prefetch、混合精度和 checkpoint。

### GShard / Switch Transformer

如果后面要碰 MoE，再读专家并行。当前主线先把 DP / TP / PP / ZeRO 站稳。

## 阅读时的共同问题

- 这篇论文切开的是数据、层，还是层内矩阵？
- 通信量随卡数怎么变？
- 它优先省显存，还是优先提高吞吐？
