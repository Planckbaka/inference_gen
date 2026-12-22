# 术语表

先记这些。后面讲义默认你见过它们。

## 模型和计算

- **Token**：模型一次处理的基本文本单位。
- **Prefill**：把 prompt 整段送进模型，生成第一个输出 token 前的阶段。
- **Decode**：之后每次只生成一个新 token。
- **Logits**：模型对下一个 token 的未归一化分数。
- **GEMM**：通用矩阵乘。Transformer 里大量时间花在这上面。

## 内存

- **权重 / parameters**：模型学到的参数。推理时通常只读。
- **激活 / activations**：某一层的中间结果。训练反向传播需要它们。
- **KV cache**：注意力里历史 token 的 Key 和 Value。decode 每一步都要读它。
- **dtype**：元素类型，决定每个数占多少字节。
- **HBM**：GPU 高带宽内存。常说的“显存”主要指它。
- **带宽受限**：时间主要花在搬数据，不是算数。
- **计算受限**：时间主要花在算数。

## 推理服务

- **TTFT**：Time To First Token，从请求到第一个 token 的时间。
- **TPOT**：Time Per Output Token，之后每个 token 的时间。
- **Throughput**：单位时间处理多少 token 或请求。
- **Continuous batching**：请求可以在不同 step 加入或离开当前 batch。
- **PagedAttention**：把 KV cache 切成固定大小的块来管理，减少碎片。
- **Prefix cache**：相同前缀的 KV 可以复用。

## 训练并行

- **Data parallel / DP**：每张卡一份模型，各算各的 batch，再同步梯度。
- **Tensor parallel / TP**：把一层里的大矩阵切到多张卡上。
- **Pipeline parallel / PP**：把不同层放到不同卡上，像流水线。
- **ZeRO / FSDP**：把优化器状态、梯度、权重切开，降低每张卡的显存。
- **AllReduce**：所有卡把梯度汇总后再发回每张卡。
- **Bubble**：流水线里有的卡在等上下游，处于空转。

## 性能数字

- **Latency**：一次操作要多久。
- **Bandwidth**：单位时间能搬多少数据。
- **Occupancy**：GPU 上同时有多少工作在跑，用来掩盖内存延迟。先建立概念即可。
