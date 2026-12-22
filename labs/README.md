# Labs

全部实验都可以在 CPU 上跑。先安装依赖：

```bash
python3 -m pip install -r requirements.txt
bash scripts/run_labs.sh
```

## 基础层

- `foundation/memory_layout.cpp`：同一块矩阵，按行走和按列走的时间差
- `foundation/tensor_bytes.py`：shape 和 dtype 怎样决定字节数
- `foundation/train_vs_infer.py`：训练和推理在梯度上的差别
- `foundation/prefill_vs_decode.py`：整段 prefill 和单步 decode 的时间

## 推理系统

- `inference/kv_cache_bytes.py`：按公式估算 KV cache
- `inference/continuous_batching_sim.py`：静态 batch 和 continuous batching 的等待时间

## 训练系统

- `training/pipeline_bubble.py`：stage 和 microbatch 怎样影响 bubble
- `training/data_parallel_sim.py`：朴素数据并行为什么每张卡都要复制训练状态

跑完后改一个参数再跑。先看数字怎么变。
