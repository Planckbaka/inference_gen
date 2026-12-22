# CUDA / C++ 复习

目标：能读懂别人的 kernel 和内存代码。先不要求独立写出高性能 kernel。

你已经能写 C++ 算法题。下面只补系统和 GPU 阅读需要的部分。

## 1. 内存里到底怎么排

一个 `float a[3][4]` 在内存里是一行接一行：

```
a[0][0] a[0][1] a[0][2] a[0][3] a[1][0] ...
```

所以按行遍历通常比按列遍历快，因为相邻访问更容易打中 cache。

实验：`labs/foundation/memory_layout.cpp`

看两个循环谁更快：

- 外层走行、内层走列
- 外层走列、内层走行

这就是后面说 coalesced access 的 CPU 版本。GPU 上，同一个 warp 里的线程如果访问相邻地址，硬件能合并成更少的内存事务。

## 2. 指针、引用、生命周期

读框架代码时先问：

- 这块内存谁分配
- 谁释放
- 指针失效了没有

CUDA 里常见的是：

```cpp
float* d_x = nullptr;
cudaMalloc(&d_x, n * sizeof(float));
cudaMemcpy(d_x, h_x, n * sizeof(float), cudaMemcpyHostToDevice);
// launch kernel
cudaFree(d_x);
```

Host 是 CPU 侧，Device 是 GPU 侧。两边指针不能混用。

## 3. 一个 kernel 在干什么

```cpp
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
```

读的时候拆成四句：

1. `__global__` 表示这是从 CPU 启动、在 GPU 上跑的函数
2. `blockIdx` / `threadIdx` 决定当前线程负责哪个元素
3. `if (i < n)` 防止越界
4. 真正的计算只有一行

启动方式：

```cpp
int threads = 256;
int blocks = (n + threads - 1) / threads;
add<<<blocks, threads>>>(d_a, d_b, d_c, n);
```

先把“很多线程同时跑同一个函数、每人处理一部分数据”建立起来。共享内存、bank conflict、occupancy 放到你能稳定读懂上面这段之后。

## 4. 和 PyTorch 的关系

`y = x + 1` 在 GPU 上最终也会变成类似的 elementwise kernel。`torch.matmul` 会走到 cuBLAS 一类高度优化的 GEMM。

所以基础层的顺序是：

1. 先会看内存和线程编号
2. 再会看 PyTorch 操作的 shape 和 dtype
3. 推理课再看框架为什么要自己写 attention kernel

## 5. 本机怎么练

没有 NVIDIA GPU 也可以先练 C++ 内存布局。有 GPU 时再装 CUDA toolkit，把 vector add 跑通。

没有 GPU 时，不要卡在安装 CUDA。主线实验用 CPU 就能建立 shape、dtype、prefill/decode 的直觉。

## 复习清单

- [ ] 能解释行优先遍历为什么通常更快
- [ ] 能指出 `cudaMalloc` / `cudaMemcpy` / kernel launch / `cudaFree` 各自做什么
- [ ] 能根据 `blockIdx`、`threadIdx`、`blockDim` 算出线程负责的下标
- [ ] 能说出 host pointer 和 device pointer 的差别
