# PyTorch FSDP 代码地图

文档：https://pytorch.org/docs/stable/fsdp.html

FSDP 是 Fully Sharded Data Parallel。它把参数、梯度、优化器状态分到各张卡上。

## 第一遍只找这些

1. 参数什么时候是完整的，什么时候是 shard
2. forward 前怎样 all-gather 参数
3. backward 后怎样 reduce-scatter 梯度
4. optimizer 只更新本地那一片

## 对照论文

读 ZeRO 论文时，把 Stage 1/2/3 和 FSDP 的行为对上。不必先陷入所有 PyTorch 内部类名。

## 本机怎么学

没有多卡时：

- 读文档和论文
- 跑 `labs/training/data_parallel_sim.py`，理解“每张卡一份完整状态”为什么费显存
- 再回头看 FSDP 为什么要切开这些状态
