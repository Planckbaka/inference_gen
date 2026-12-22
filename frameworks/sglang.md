# SGLang 代码地图

仓库：https://github.com/sgl-project/sglang

SGLang 适合在看完 vLLM 之后读。重点看它怎样表达生成程序，以及怎样做 prefix 复用。

## 第一遍只找这些

1. **前端语言 / runtime 入口**：请求或程序从哪进来
2. **Scheduler**：batch 怎样形成
3. **Radix cache / prefix cache**：相同前缀怎样复用 KV
4. **Model runner**：forward 在哪里发生

## 和 vLLM 对照着读

不要问“哪个更好”，先问：

- 两者的请求队列分别在哪
- KV 复用的索引结构有什么不同
- 调度时优先保证延迟还是吞吐

## 读完应能指出

- 一个带公共前缀的请求怎样命中 cache
- cache 未命中时要重新 prefill 哪一段
