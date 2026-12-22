# 怎么读框架代码

大仓库不要从 `csrc/` 第一行读到最后一行。按路径读。

## 四步

1. **找入口**  
   用户请求或 `Trainer.step` 从哪个函数进来。
2. **找调度**  
   谁决定这一轮跑哪些样本、哪些层、哪些卡。
3. **找状态**  
   权重、激活、KV cache、优化器状态分别在哪分配。
4. **找 kernel 边界**  
   Python 在哪里把工作交给 CUDA / Triton / NCCL。先标出边界，再决定要不要钻进去。

## 每次只追一条调用链

例如推理：

```
HTTP request
  -> engine / scheduler
  -> allocate KV blocks
  -> model forward
  -> sample next token
```

例如训练：

```
batch
  -> forward
  -> backward
  -> reduce gradients
  -> optimizer step
```

把这条链画在纸上，比做完整目录摘要更有用。

## 和实验对照

读到一个概念，就回到对应 lab 改一个参数。例如读完 KV cache 公式，就改 `labs/inference/kv_cache_bytes.py` 里的 `seq_len` 和 `batch`。
