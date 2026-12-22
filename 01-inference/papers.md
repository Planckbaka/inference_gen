# 推理系统论文

先读摘要、图和实验设置，再决定要不要抠公式。每篇用 `papers/reading-template.md` 记一页。

## 必读

### 1. PagedAttention / vLLM

- 论文：Efficient Memory Management for Large Language Model Serving with PagedAttention
- 会议：SOSP 2023
- 链接：https://arxiv.org/abs/2309.06180
- 读的时候盯住：
  - KV cache 的内存碎片从哪来
  - block table 怎么把逻辑位置映射到物理块
  - 实验里吞吐提升来自分页，还是来自分页之后更大的 batch

### 2. Orca

- 论文：Orca: A Distributed Serving System for Transformer-Based Generative Models
- 会议：OSDI 2022
- 链接：https://www.usenix.org/conference/osdi22/presentation/yu
- 读的时候盯住：
  - iteration-level scheduling 是什么
  - 它和 request-level batching 差在哪
  - 这是 continuous batching 的重要前身

### 3. DistServe

- 论文：DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving
- 会议：OSDI 2024
- 链接：https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin
- PDF：https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf
- 读的时候盯住：
  - prefill 和 decode 为什么互相干扰
  - 拆开之后，KV 必须从 prefill 机器传到 decode 机器
  - goodput 和 throughput 有什么不同

## 第二遍再读

### Mooncake

- 论文：Mooncake: Trading More Storage for Less Computation
- 会议：FAST 2025
- 链接：https://www.usenix.org/conference/fast25/presentation/qin
- PDF：https://www.usenix.org/system/files/fast25-qin.pdf
- 适合在你已经理解 DistServe 之后再读。它把 KV cache 做成集群级存储和传输问题。

### Sarathi-Serve

- 论文：Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve
- 会议：OSDI 2024
- 链接：https://www.usenix.org/conference/osdi24/presentation/agrawal
- 盯住 chunked prefill：把长 prompt 切开，避免一次 prefill 堵住 decode。

## 阅读时的共同问题

- 这篇论文的瓶颈是算力、内存容量，还是调度？
- 它优化的是 TTFT、TPOT，还是吞吐？
- 如果只能在单机 CPU 上验证，你能复现的是哪一个直觉，而不是哪一个绝对数字？
