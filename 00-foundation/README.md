# 基础层

这门课补三件事：内存和带宽直觉、CUDA/C++ 复习、PyTorch 在训练和推理时到底跑了什么。

你已经会 Python 和 PyTorch 常用 API。这里不重复 `nn.Linear` 怎么调用，而是看这些调用背后的成本和形状。

## 本课地图

1. 用已有背景接上系统课：`bridge-from-your-background.md`
2. 术语：`glossary.md`
3. CUDA/C++ 复习：`cuda-cpp-review.md`
4. 实验在 `labs/foundation/`

## 必须建立的直觉

### 1. 计算和搬运是两件事

GPU 或 CPU 做矩阵乘是计算。把权重、激活、KV cache 从内存搬到计算单元是搬运。很多推理瓶颈出在搬运，不是 FLOPs 不够。

粗算：

- 计算量看矩阵形状，例如 `(M, K) x (K, N)` 大约 `2MKN` 次乘加
- 搬运量看你读了多少字节、写了多少字节

如果一个操作算得很少、却要把很大一块内存读一遍，它就是带宽受限。decode 阶段经常是这样。

### 2. dtype 直接决定容量

同样的 shape：

- `float32`：4 字节
- `float16` / `bfloat16`：2 字节
- `int8`：1 字节

7B 模型如果按 fp16 存权重，光权重就大约 14 GB。这还没算激活和 KV cache。

### 3. 训练和推理不是同一张图

训练要保留中间激活，反向再走一遍。推理通常 `torch.no_grad()`，不算梯度，也不为反向保存那么多中间结果。所以同样一个 forward，训练更吃显存。

### 4. Prefill 和 decode 的形状不同

- Prefill：一次吃进整段 prompt，矩阵比较“胖”，更像训练里的大 GEMM
- Decode：每次只进 1 个新 token，却要读完整段历史的 KV cache，矩阵比较“瘦”

后面推理课会反复用到这个差别。

## 实验顺序

```bash
g++ -O2 -std=c++17 labs/foundation/memory_layout.cpp -o labs/foundation/memory_layout
./labs/foundation/memory_layout

python3 labs/foundation/tensor_bytes.py
python3 labs/foundation/train_vs_infer.py
python3 labs/foundation/prefill_vs_decode.py
```

每个实验跑完后，改一个参数再跑一次：矩阵边长、batch、dtype、prompt 长度。先观察数字怎么变，再回头看讲义。
