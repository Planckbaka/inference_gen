# inference_gen

按你现在的背景来排的 AI Infra 学习仓库。当前只开三门课：

1. **基础层**：把 CUDA/C++、PyTorch 运行时、以及读系统论文需要的性能直觉补齐
2. **推理系统**：KV cache、 continuous batching、PagedAttention、prefill/decode
3. **训练系统**：数据并行、张量并行、流水线并行、ZeRO/FSDP

通信、RDMA、NCCL 会在训练课里作为必要背景出现，先不单开第四门课。

## 你现在的起点

- CUDA / C++：一般，需要复习
- PyTorch：会正常调用
- Triton、SGLang、vLLM 源码：还没接触
- 语言：C++（算法题）、Go（后端）、TypeScript（前端）、Python（计算和 PyTorch）
- 书：读过 DDIA，缺少对应实践

所以课程默认你能写 Python 和 C++，但不假设你写过 GPU kernel 或读过推理引擎代码。

## 怎么学

按 `LEARNING_PATH.md` 的顺序走。每一课都有：

- 先建立直觉
- 再读一篇论文或一份框架代码地图
- 最后跑一个本机实验

```bash
python3 -m pip install -r requirements.txt
bash scripts/run_labs.sh
```

实验默认在 CPU 上跑。有 NVIDIA GPU 时，同一份脚本会多跑 CUDA 相关检查；没有 GPU 也不影响主线。

## 目录

| 路径 | 内容 |
| --- | --- |
| `00-foundation/` | 基础层讲义、术语、CUDA/C++ 复习 |
| `01-inference/` | 推理系统讲义、论文、框架代码地图 |
| `02-training/` | 训练系统讲义、论文、框架代码地图 |
| `labs/` | 可运行实验 |
| `papers/` | 论文阅读模板 |
| `frameworks/` | 怎么读 PyTorch / vLLM / SGLang / Megatron 源码 |

## 硬件边界

这台学习路径按普通笔记本可起步来设计。真多卡训练、NCCL、RDMA 需要额外机器。仓库会把“本机能量到的”和“只能先读懂的”分开写。
