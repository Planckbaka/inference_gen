# vLLM 代码地图

仓库：https://github.com/vllm-project/vllm

先建立 serving 路径，再看 kernel。

## 第一遍只找这些

不同版本目录名会变，所以按职责找，不要死记路径：

1. **API / engine 入口**：请求从哪进来
2. **Scheduler**：waiting / running 队列怎么切换
3. **KV cache / block manager**：block 怎么分配、释放、做 prefix 命中
4. **Model runner / worker**：真正调用模型 forward 的地方
5. **Attention backend**：PagedAttention 或其它 attention 实现的边界

## 第一遍先不看

- 全部 CUDA kernel 细节
- 所有量化后端
- 所有硬件插件

## 对照论文

读代码前先读 `01-inference/papers.md` 里的 PagedAttention。代码里的 block table 就是论文那张映射表。

## 读完应能指出

- 一个新请求的 KV block 在哪里被分配
- 一个结束请求的 block 在哪里被释放
- decode 一步是谁在调用模型
