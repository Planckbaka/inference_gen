# Megatron-LM 代码地图

仓库：https://github.com/NVIDIA/Megatron-LM

## 第一遍只找这些

1. **训练入口**：一次 iteration 从哪开始
2. **Parallel state**：当前进程属于哪个 TP/PP/DP group
3. **Tensor parallel layers**：ColumnParallelLinear / RowParallelLinear 一类层
4. **Pipeline schedule**：microbatch 怎样在 stage 之间传递
5. **通信调用点**：all-reduce / all-gather / send-recv 出现在哪

## 对照论文

先读 Megatron-LM 论文，再看平行线性层。论文里切开的矩阵，应对到具体 `forward` 里的通信。

## 读完应能指出

- 一层 MLP 在 TP 下，哪一步之后必须通信
- PP 的一个 stage 持有哪些层
