# 学习路径

目标不是一次看完所有框架，而是按「基础层 → 推理系统 → 训练系统」建立能读论文、能跟源码、能做小实验的能力。

建议节奏：每课先读讲义，再跑对应 lab，最后用 `papers/reading-template.md` 记一页笔记。

## 第 0 步：对齐背景

读：

- `00-foundation/bridge-from-your-background.md`
- `00-foundation/glossary.md`

你已经会的东西怎么接到 AI Infra 上，先在这里对齐。

## 第一门课：基础层

先复习写系统和看性能时真正会用到的部分，不先上 Triton。

1. `00-foundation/README.md`
2. `00-foundation/cuda-cpp-review.md`
3. 实验：
   - `labs/foundation/memory_layout.cpp`
   - `labs/foundation/tensor_bytes.py`
   - `labs/foundation/train_vs_infer.py`
   - `labs/foundation/prefill_vs_decode.py`

学完应能回答：

- 一块 tensor 占多少字节，为什么 shape 和 dtype 会决定显存
- 训练一步和推理一步在计算图上差在哪
- prefill 和 decode 为什么一个吃算力、一个更吃内存带宽

## 第二门课：推理系统

1. `01-inference/README.md`
2. `01-inference/papers.md`
3. `01-inference/framework-map.md`
4. `frameworks/how-to-read-code.md`
5. `frameworks/pytorch.md`
6. `frameworks/vllm.md`
7. `frameworks/sglang.md`
8. 实验：
   - `labs/inference/kv_cache_bytes.py`
   - `labs/inference/continuous_batching_sim.py`

学完应能回答：

- KV cache 为什么会成为推理服务的主存瓶颈
- continuous batching 在调度什么
- vLLM 和 SGLang 各自先看哪几个目录

Triton 放到推理课末尾，作为「以后写 kernel 的入口」，现在只要求知道它解决什么问题：`frameworks/triton.md`。

## 第三门课：训练系统

1. `02-training/README.md`
2. `02-training/papers.md`
3. `02-training/framework-map.md`
4. `frameworks/megatron.md`
5. `frameworks/fsdp.md`
6. 实验：
   - `labs/training/pipeline_bubble.py`
   - `labs/training/data_parallel_sim.py`

学完应能回答：

- 数据并行、张量并行、流水线并行各自切开了什么
- 为什么大模型训练会被通信卡住
- FSDP / ZeRO 在省哪一块显存

## 每课的完成标准

- 讲义里的问题能用自己的话讲出来
- lab 能跑通，并改一个参数看结果怎么变
- 论文笔记至少写清：问题、方法、实验、和你已有知识的连接
