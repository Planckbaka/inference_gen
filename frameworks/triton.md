# Triton 入口

仓库和教程：https://github.com/triton-lang/triton

Triton 是写 GPU kernel 的 Python DSL。你现在不必先学完它。

## 它解决什么问题

CUDA C++ 能写 kernel，但索引、内存搬运、启动配置都要自己管。Triton 让你用更接近 NumPy 的方式写块级计算，再编译到 GPU。

vLLM、SGLang 里不少高性能 kernel 是 Triton 或 CUDA 写的。读框架时，看到 `@triton.jit` 就知道这里已经越过 Python 调度层，进入 kernel 层。

## 什么时候开始学

同时满足这三条再开始：

1. `00-foundation/cuda-cpp-review.md` 的复习清单能勾完
2. 推理课的 KV cache 和调度已经能讲清
3. 你能看懂一个 vector-add 或 matmul 的 Triton 教程在算什么 shape

第一份教程只做官方 vector addition。先对照 CUDA 复习里的线程下标，看 Triton 怎样用 `tl.program_id` 表示“我是哪一块”。
