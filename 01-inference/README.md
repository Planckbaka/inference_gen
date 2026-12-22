# 推理系统

推理系统要在延迟和吞吐之间做调度。模型本身只是其中一块。

## 先抓住一条请求的一生

1. 用户请求到达，进入 waiting queue
2. 调度器决定这一轮哪些请求一起跑
3. 如果是新请求，先做 prefill，写出第一批 KV cache
4. 之后每一步 decode 生成一个 token，并追加 KV
5. 请求结束后释放或缓存它的 KV

TTFT 主要受 prefill 和排队影响。TPOT 主要受 decode 影响。

## KV cache 为什么重要

注意力要看历史 token。如果每生成一个新 token 都把整段历史重算一遍，成本会随长度快速上升。KV cache 把历史的 Key 和 Value 存下来，decode 时只算新 token 的 Q，再和缓存的 K/V 做注意力。

代价是内存。粗算公式：

```
KV bytes ≈ 2 * layers * batch * seq_len * kv_heads * head_dim * dtype_size
```

前面的 2 是 K 和 V 两份。seq_len 越长、并发请求越多，这块内存越大。

实验：`labs/inference/kv_cache_bytes.py`

## Continuous batching

静态 batch 要等一整批请求都结束。生成长度不同时，短请求会空等。

Continuous batching 允许：

- 有的请求已经结束，位置让给新请求
- 同一轮里，有的请求在 prefill，有的在 decode

调度器要同时考虑：剩余显存、最大 batch、谁已经等太久。

实验：`labs/inference/continuous_batching_sim.py`

这个模拟器不跑真模型，只模拟请求到达、占用 slot、生成不同长度。先看吞吐和等待时间怎么随策略变化。

## PagedAttention 在解决什么

如果每个请求按最大长度预留一整段连续 KV，短请求会浪费很多空间，而且难以插入新请求。

PagedAttention 把 KV 切成固定大小的 block，用一张表把逻辑 token 位置映射到物理 block。这样更像操作系统的分页。你读过 DDIA 或操作系统的话，这个类比可以直接用。

## 本课阅读顺序

1. 本页
2. `papers.md`
3. `framework-map.md`
4. `frameworks/vllm.md`
5. `frameworks/sglang.md`
6. 最后看 `frameworks/triton.md`，知道 kernel 层在哪

## 学完要能讲清的问题

- 为什么 decode 常常是带宽受限
- KV cache 大小由哪些量决定
- continuous batching 比静态 batch 多调度了什么
- PagedAttention 减少的是哪一种浪费
