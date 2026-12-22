# 训练框架代码地图

## 建议顺序

1. 先在自己的小脚本里分清 `forward` / `backward` / `optimizer.step`
2. 再读 PyTorch FSDP，看单机多卡怎样切状态  
   见 `frameworks/fsdp.md`
3. 再读 Megatron-LM，看 TP/PP 怎样落到层实现  
   见 `frameworks/megatron.md`

## 读代码时的固定问题

- 参数现在是完整的，还是已经 shard
- 梯度在哪里同步
- 激活是保存、重算，还是卸载
- 一次 step 里通信发生在哪几个调用点

## 本机实践

```bash
git clone --depth 1 https://github.com/pytorch/pytorch.git /tmp/pytorch
git clone --depth 1 https://github.com/NVIDIA/Megatron-LM.git /tmp/Megatron-LM
```

没有多卡时，以读代码和跑 `labs/training/` 的模拟实验为主。模拟实验用来建立 bubble 和梯度同步的数量关系，不代替真集群测量。
