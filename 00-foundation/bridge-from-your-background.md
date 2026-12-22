# 从你已有的背景接过来

你不是从零开始。缺的是把已有技能接到 GPU、推理服务和训练集群上。

## DDIA → 推理和训练系统

DDIA 里这些概念会直接出现：

| DDIA 概念 | 在 AI Infra 里的对应 |
| --- | --- |
| 缓存 | KV cache、prefix cache |
| 分区 | 张量并行、流水线并行、专家并行 |
| 复制 | 数据并行里每张卡一份完整模型，或 ZeRO 把状态切开 |
| 批处理 | continuous batching |
| 尾延迟 | TTFT、TPOT、P99 |
| 反压和排队 | 推理服务器的 waiting queue |

读 DDIA 时你已经知道“状态放哪、怎么切、怎么排队”。推理引擎做的是同一类事，只是状态换成了 GPU 上的 KV cache，延迟目标换成了每个 token。

## Go 后端 → 推理服务

你写过 Go web backend。推理服务也可以先看成一个服务器：

- 请求进来
- 排队
- 组成一个 batch
- 跑模型
- 把 token 流式返回

差别是：一次“处理请求”可能持续几十到几百个 decode step，而且每个 step 都要碰 GPU 内存里的 KV cache。调度器决定谁先跑、谁的 cache 留下、谁被换出。

看 vLLM / SGLang 时，先找 scheduler、block manager、API server，会比先扎进 CUDA kernel 更容易。

## C++ 算法题 → CUDA/C++

LeetCode 里的 C++ 足够你读 kernel 的控制流。还需要补的是：

- 指针和多维数组在内存里怎么排
- 栈、堆、静态区
- 缓存局部性
- 线程和同步的基本图像

`cuda-cpp-review.md` 只复习这些。先能读懂别人的 kernel，再考虑自己写。

## PyTorch 会用 → 系统视角

你会 `model(x)`、`loss.backward()`、`optimizer.step()`。系统课要多问一句：

- 这个 tensor 在哪块内存上
- 这一步分配了多少新内存
- 有没有不必要的同步
- batch 变大时，先撞上算力还是先撞上内存

`labs/foundation/` 就是练这几个问题。

## 还没接触的框架怎么放

- **vLLM / SGLang**：推理课的主阅读对象。先看调度和 KV cache 管理，不先看全部 kernel。
- **Triton**：写 GPU kernel 的 Python DSL。等 CUDA 复习和推理主线过完再看。
- **Megatron / FSDP**：训练课的主阅读对象。
