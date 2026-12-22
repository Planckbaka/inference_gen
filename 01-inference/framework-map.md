# 推理框架代码地图

现在的目标是知道“先打开哪个文件”，不是把仓库读完。

## 建议顺序

1. PyTorch：确认你能从 Python API 走到模块边界  
   见 `frameworks/pytorch.md`
2. vLLM：看 serving 和 KV cache 管理  
   见 `frameworks/vllm.md`
3. SGLang：看另一套调度和 prefix cache 设计  
   见 `frameworks/sglang.md`
4. Triton：知道高性能 kernel 常用什么语言写  
   见 `frameworks/triton.md`

## 读代码时的固定问题

每打开一个目录，先回答：

- 请求从哪个函数进来
- batch 在哪里形成
- KV cache 在哪里分配和释放
- 真正的 model forward 在哪里被调用

这四个问题能把大仓库收成一条路径。

## 本机实践

框架源码可以先 clone 下来读，不必先部署完整服务：

```bash
git clone --depth 1 https://github.com/vllm-project/vllm.git /tmp/vllm
git clone --depth 1 https://github.com/sgl-project/sglang.git /tmp/sglang
```

读的时候对照 `frameworks/how-to-read-code.md`。
