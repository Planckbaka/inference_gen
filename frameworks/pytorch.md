# PyTorch 代码地图

你已经会用 PyTorch。这里看运行时边界。

## 先看这些对象

- `torch.Tensor`：shape、dtype、device、是否需要 grad
- `torch.nn.Module`：参数注册和 `forward`
- `torch.autograd`：训练时怎样记下反向
- `torch.cuda`：有 GPU 时的设备和同步

## 建议阅读

本机如果安装了 PyTorch，可以直接看包内 Python 代码：

```bash
python3 -c "import torch,inspect,os; print(os.path.dirname(inspect.getfile(torch)))"
```

优先读：

- `nn/modules/linear.py`：一层线性变换怎样调用底层 matmul
- `autograd` 相关文档：为什么 `no_grad` 会改变内存行为

不必先读完整 C++ 后端。

## 对照实验

- `labs/foundation/tensor_bytes.py`
- `labs/foundation/train_vs_infer.py`
- `labs/foundation/prefill_vs_decode.py`
