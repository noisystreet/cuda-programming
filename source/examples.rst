示例程序
============

本章示例源码位于仓库根目录的 ``examples/`` 下，均包含错误检查和结果校验，可直接编译运行：

.. code-block:: bash

    make -C examples        # 编译全部示例，产物在 examples/bin/ 下
    make -C examples run    # 依次运行全部示例
    make -C examples clean  # 清理编译产物

数组相加
------------

向量加法演示最基本的线程索引计算、边界检查和主机/设备间数据传输。核心 kernel 如下，完整代码见 ``examples/02_vector_add.cu``：

.. code-block:: cuda

    __global__ void vec_add(const float* a, const float* b, float* c, int n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            c[idx] = a[idx] + b[idx];
        }
    }

    // 启动时按元素总数向上取整计算 block 数量
    const int block = 256;
    const int grid = (n + block - 1) / block;
    vec_add<<<grid, block>>>(d_a, d_b, d_c, n);

主机侧调用顺序为：``cudaMalloc`` 分配设备内存 → ``cudaMemcpy`` 拷贝输入 → 启动 kernel → ``cudaDeviceSynchronize`` （或隐式同步的 ``cudaMemcpy`` ）等待完成 → 拷贝结果回主机 → ``cudaFree`` 释放。

访存带宽：grid-stride 与向量化
----------------------------------

数组相加这类 kernel 的瓶颈在显存带宽而不是计算，写法差别直接反映在 GB/s 上。``examples/13_grid_stride.cu`` 在同一份 16M 元素的数据上对比三种写法：

+ 一次性覆盖：线程数等于元素数，grid = 65536
+ grid-stride loop：grid 固定为"SM 数 × 每 SM 驻留 block 数"，与数据规模无关
+ grid-stride + ``float4`` ：每个线程一次搬运 16 字节

.. code-block:: cuda

    // grid-stride：stride 是整张 grid 的线程总数
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = fmaf(kAlpha, x[i], y[i]);
    }

    // 向量化：x、y 已按 float4 解释，n4 = n / 4
    const int stride4 = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride4) {
        float4 xv = x[i];
        float4 yv = y[i];
        yv.x = fmaf(kAlpha, xv.x, yv.x);
        yv.y = fmaf(kAlpha, xv.y, yv.y);
        yv.z = fmaf(kAlpha, xv.z, yv.z);
        yv.w = fmaf(kAlpha, xv.w, yv.w);
        y[i] = yv;
    }

程序会打印每种写法的 grid、耗时和带宽（``12 * n / 耗时``，因为每个元素读 x、读 y、写 y）。grid 一栏能直接看出 65536 与 144 的差别；最后一行的 ``verify float4: PASS`` 校验向量化版本的结果。在 RTX 4060 Laptop 上实测，三种写法的带宽分别约为 197 / 201 / 206 GB/s —— 都只有显存带宽峰值（272 GB/s）的七成多，说明这个 kernel 已经被带宽卡住，换写法只能在几个百分点上打转。

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

注意 ``float4`` 要求指针 16 字节对齐（``cudaMalloc`` 的返回值满足），且元素总数要是 4 的倍数，否则尾部元素会漏算。理论上限与优化思路见 :doc:`basics` 的 grid-stride 一节和 :doc:`performance` 的访存优化一节。

矩阵乘法
------------

朴素实现让每个线程计算输出矩阵的一个元素，但重复从全局内存读取 A 和 B。分块（tiling）实现让一个 block 协作把数据分块加载到 shared memory，再在片上复用，示例见 ``examples/06_matmul_tiled.cu``：

.. code-block:: cuda

    constexpr int TILE = 16;

    __global__ void matmul_tiled(const float* a, const float* b, float* c,
                                 int m, int n, int k) {
        __shared__ float as[TILE][TILE];
        __shared__ float bs[TILE][TILE];

        int row = blockIdx.y * TILE + threadIdx.y;
        int col = blockIdx.x * TILE + threadIdx.x;
        float sum = 0.0f;

        for (int tile_k = 0; tile_k < k; tile_k += TILE) {
            int a_col = tile_k + threadIdx.x;
            int b_row = tile_k + threadIdx.y;
            as[threadIdx.y][threadIdx.x] =
                (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
            bs[threadIdx.y][threadIdx.x] =
                (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
            __syncthreads();

            for (int t = 0; t < TILE; ++t) {
                sum += as[threadIdx.y][t] * bs[t][threadIdx.x];
            }
            __syncthreads();
        }

        if (row < m && col < n) {
            c[row * n + col] = sum;
        }
    }

注意每次迭代末尾的 ``__syncthreads()`` 不能省略，否则下一轮加载会覆盖其他线程尚未读完的 shared memory 数据。在 RTX 4060 上以 512×512×512 测试，该实现相对朴素实现约有明显加速；Tensor Core 实现见后文。

归约
------------

归约（reduction）把一组数据汇总成一个值，求和、求最值、求均方根都属于这一类。它是并行程序的第二个通用模式（第一个是矩阵式的逐元素并行），难点在于 **跨线程合并结果**。

``examples/09_reduction.cu`` 用同一份 16M 元素的输入实现了三种写法：

**1. shared memory 树形归约**

每个 block 先把数据读进 shared memory，再按一半的步长两两相加，每轮之间 ``__syncthreads()``：

.. code-block:: cuda

    __shared__ float sdata[kBlock];
    sdata[tid] = (idx < n) ? in[idx] : 0.0f;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

把步长从 ``blockDim.x / 2`` 开始递减，而不是从 1 开始递增，是为了让活跃线程在头几轮就集中在同一批 warp 上，减少空转的 warp 数。

**2. warp shuffle 归约**

一个 block 有 8 个 warp，前 5 轮归约完全可以留在寄存器里做，用 ``__shfl_down_sync`` 直接把相邻 lane 的值取过来：

.. code-block:: cuda

    float v = (idx < n) ? in[idx] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if ((tid & 31) == 0) {
        warp_sums[tid >> 5] = v;   // 每个 warp 只剩 lane 0 有值
    }
    __syncthreads();
    // 再让第一个 warp 把 8 个部分和归约一次

这种做法省掉了 shared memory 往返和 5 次 ``__syncthreads()``，是现在的主流写法。

**3. 原子累加**

最简单粗暴：每个线程直接 ``atomicAdd(out, in[idx])``。所有线程争抢同一个地址，完全串行。

在 RTX 4060 Laptop 上的实测（16M 元素，绝对值随 GPU 状态浮动，比值更稳定）：

.. list-table::
   :header-rows: 1

   * - 写法
     - 耗时
     - 相对误差
     - 说明
   * - shared 树形
     - 0.70 ms
     - 3.6e-08
     - 基线
   * - warp shuffle
     - 0.41 ms
     - 3.6e-08
     - 比树形快约 1.7x
   * - 原子累加
     - 26.0 ms
     - 1.7e-02
     - 比 shuffle 慢约 63x

原子版本的 1.7% 误差不是 bug，而是浮点累加顺序不确定导致的精度损失——这和性能无关，但意味着 **原子累加不能用于要求确定性的场景**。此外，block 级归约只产出每个 block 的部分和，还需要第二个 kernel（或主机侧）把部分和再合并一次；示例中的 ``final_reduce`` 就是这一步。

线程栅栏与跨 block 同步
----------------------------

上面的两段式归约需要两次 launch 和一次全局同步。``examples/14_memory_fence.cu`` 换了个思路：让"最后一个写完的 block"顺手把收尾做掉，一次 launch 完成整个归约。核心是用 ``__threadfence()`` + ``atomicInc`` 判断自己是不是最后一个：

.. code-block:: cuda

    __device__ unsigned int g_retired = 0;   // 已写完部分和的 block 数

    // ...
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = v;
        __threadfence();                       // 先让部分和对其他 block 可见
        unsigned int ticket = atomicInc(&g_retired, gridDim.x - 1);
        am_last = (ticket == gridDim.x - 1);   // 领到最后一个号
    }
    __syncthreads();                           // 把 am_last 广播给整个 block

    if (am_last) {
        float sum = 0.0f;
        for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x) {
            sum += partial[i];
        }
        // ... 再归约一次并写回 out[0] ...
    }

三个关键点：

+ ``__threadfence()`` 不能省。没有它，最后一个 block 可能在别的 block 的部分和还停留在写缓冲时就开读，得到的是旧值
+ ``atomicInc(&g_retired, gridDim.x - 1)`` 计数到上限后自动回绕到 0，所以每次 launch 结束计数器自动归零，主机侧不需要重置
+ ``am_last`` 是 shared 变量，必须靠 ``__syncthreads()`` 广播；让其他线程直接读 thread 0 的局部变量是错的

示例在 16M 和 1M 元素上各跑一遍，并校验两种写法的结果（相对误差约 3.6e-08，来自浮点累加顺序差异）：

.. list-table::
   :header-rows: 1

   * - 数据量
     - 两段式
     - 单段式
     - 加速比
   * - 16M 元素
     - 约 0.27 ms
     - 约 0.27 ms
     - 1.00x
   * - 1M 元素
     - 约 5.7 µs
     - 约 5.0 µs
     - 1.15x

结论比"能不能省一次 launch"更微妙：单段式省下的就是那一次 launch 的时间，kernel 越短它占比越高。16M 元素时 kernel 本身已经 0.27 ms，省下的几微秒被完全掩盖；1M 元素时 kernel 只有几微秒，才能看出 15% 左右的差距。

还有两个前提：

+ grid 尺寸要固定在同时驻留的 block 数（示例是 144 个）。如果像朴素写法那样给每个元素一个 block（16M 元素就是 65536 个 block），每个 block 都要做一次 ``__threadfence()`` 和一次**同地址**的 ``atomicInc``，实际测下来单段式反而比两段式慢 25% 左右
+ 这类错误的特点是小数据量下经常"碰巧正确"，数据量一大才偶发，因此不要靠跑通一次就认为写对了

内存模型、fence 的准确语义以及自旋等待的死锁风险见 :doc:`memory_model`。

原子操作
------------

原子操作保证对同一地址的读-改-写在所有线程之间不可分割。CUDA 提供 ``atomicAdd`` 、 ``atomicSub`` 、 ``atomicExch`` 、 ``atomicMin`` 、 ``atomicMax`` 、 ``atomicCAS`` 等，整型和 ``float`` 都支持，返回值是操作前的旧值。

``atomicCAS`` 是实现自定义原子的基础，例如用位运算实现没有现成接口的原子操作：

.. code-block:: cuda

    // 等价于 atomicAdd，演示 CAS 循环的写法
    __device__ int atomic_add_cas(int* addr, int val) {
        int old = *addr;
        int assumed = 0;
        do {
            assumed = old;
            old = atomicCAS(addr, assumed, assumed + val);
        } while (assumed != old);
        return old;
    }

原子操作真正的性能陷阱是 **热点地址**。``examples/10_atomics.cu`` 统计 16M 个元素落入 256 个 bin 的直方图，对比两种做法：

+ 全局直方图：每个线程直接 ``atomicAdd(&hist[bin], 1)``
+ shared 私有直方图：每 block 先在 shared memory 里累计，最后只对全局做 256 次原子加

.. code-block:: cuda

    __shared__ int local[kBins];
    // ... 初始化为 0 并 __syncthreads() ...
    atomicAdd(&local[in[idx] % kBins], 1);   // 冲突被限制在 block 内
    __syncthreads();
    for (int i = threadIdx.x; i < kBins; i += blockDim.x) {
        if (local[i] != 0) {
            atomicAdd(&hist[i], local[i]);   // 每个 block 只提交一次
        }
    }

实测结果（两种写法结果一致，比值稳定在 6 倍左右）：

.. list-table::
   :header-rows: 1

   * - 写法
     - 耗时
     - 加速比
   * - 全局原子
     - 4.1 ms
     - 1.00x
   * - shared 私有直方图
     - 0.6 ~ 0.7 ms
     - 约 5.9x

减少原子竞争的思路可以归纳为三条：把累加搬到片上（shared memory）、按地址分片让不同 warp 负责不同区间、减少参与累加的线程数（先做 warp 内归约再原子加一次）。

warp 级原语
----------------

同一 warp 的 32 个 lane 共享指令流，可以用 warp 级原语直接在寄存器之间交换数据，不必经过 shared memory。``examples/15_warp_primitives.cu`` 用四个原语实现了 warp 聚合的直方图：

+ ``__ballot_sync`` 算出本轮真正有效的 lane（处理不完整 warp 的尾巴）
+ ``__match_any_sync`` 找出与当前 lane 命中同一个 bin 的所有 lane
+ ``__ffs`` 从掩码中取最低位的 lane 号，作为这一组的 leader
+ ``__popc`` 数出这一组有多少 lane，由 leader 一次性提交

.. code-block:: cuda

    for (int base = blockIdx.x * blockDim.x; base < n; base += stride) {
        int i = base + threadIdx.x;
        bool valid = i < n;
        unsigned int mask = __ballot_sync(0xffffffffu, valid);
        int bin = valid ? (in[i] & (kBins - 1)) : -1;

        unsigned int peers = 0;
        if (valid) {
            peers = __match_any_sync(mask, bin);
        }
        int leader = __ffs(peers) - 1;
        if ((threadIdx.x & 31) == leader) {
            atomicAdd(&hist[bin], __popc(peers));   // 32 次原子加压成 1 次
        }
    }

效果是把"每个线程一次原子加"压缩成"每个 warp 每个 bin 一次原子加"，冲突越集中在少数 bin 上收益越大。示例把 bin 数取成 8，让同一个 warp 里大量 lane 命中同一个 bin，然后和朴素写法并排计时，并逐 bin 校验结果。RTX 4060 Laptop 上 16M 元素实测：朴素写法约 1.88 ms，warp 聚合约 0.50 ms，约 3.8 倍。

.. tip::

   这个优化对 bin 数很敏感。把 bin 数改成 256 后，同一 warp 内命中同一个 bin 的 lane 只剩两三个，聚合省下的原子操作抵不过多出来的三条 warp 原语，实测两种写法基本持平（都约 3.5 ms）。所以先判断冲突是否真的存在，再决定要不要聚合。

同一个文件里还有一个 ``__shfl_up_sync`` 的前缀和示例：每个 lane 从左边相邻 lane 取值累加，经过 5 轮就能得到 warp 内的完整前缀和，全程不碰 shared memory：

.. code-block:: cuda

    int v = in[i];
    for (int offset = 1; offset < 32; offset <<= 1) {
        int nv = __shfl_up_sync(0xffffffffu, v, offset);
        if ((threadIdx.x & 31) >= offset) {
            v += nv;
        }
    }
    out[i] = v;   // 每个 lane 拿到本 warp 内到自己的累计值

两点约束：

+ Volta 之后，warp 原语的 mask 必须写"实际参与的 lane"。示例里的循环条件按 block 统一，所有 lane 都会参与；如果部分线程已经 ``return``，写死 ``0xffffffffu`` 就是未定义行为
+ ``__match_any_sync`` / ``__match_all_sync`` 需要 sm_70 及以上；``__shfl_*_sync``、``__ballot_sync`` 在更老的架构上也能用，但 mask 会被忽略

原语清单、内存序以及 mask 的完整规则见 :doc:`memory_model`。

shared memory 与 bank conflict
------------------------------------

shared memory 被切成 32 个 bank（与 warp 大小一致），每个 bank 宽 4 字节，地址按 ``地址 / 4 % 32`` 映射到 bank。一个 warp 的 32 个 lane 如果访问落在 **同一个 bank 的不同地址** 上，硬件只能串行处理，称为 bank conflict；如果落在同一地址，则走广播，不算冲突。

最典型的冲突场景是按列访问二维数组。假定 shared memory 里有一块 ``[32][32]`` 的 tile，``STRIDE`` 是每行元素个数：

.. code-block:: cuda

    extern __shared__ float tile[];   // 大小在 launch 时给出
    // 每个 lane 读不同行的同一列，地址间隔正好是 STRIDE
    acc += tile[lane * STRIDE + col];

``STRIDE = 32`` 时 32 个 lane 的地址都是 ``lane * 32 + col``，除以 4 取模 32 后全部落在同一个 bank，形成 32 路冲突；把行宽补一列变成 ``STRIDE = 33``，bank 索引随行号轮转，冲突消失。

``examples/11_bank_conflict.cu`` 用同一个 kernel 模板只改动态 shared memory 的字节数，实测（单个 warp，4 个独立累加器）：

.. list-table::
   :header-rows: 1

   * - 行宽
     - 耗时
     - 说明
   * - ``STRIDE = 32``
     - 5 ~ 6 ms
     - 32 路冲突
   * - ``STRIDE = 33``
     - 约 0.5 ms
     - 无冲突，快约 10 倍

理论上限是 32 倍，实测稳定在 10 倍左右，差距来自指令发射和其他访存的掩盖。这个例子同时演示了动态 shared memory 的用法：内核里声明 ``extern __shared__ float tile[];`` ，启动时在第三个参数写字节数 ``kernel<<<grid, block, bytes>>>(...)``。动态分配的 shared memory 不占静态配额，但默认单个 block 上限是 48 KB，要用更多需要 ``cudaFuncSetAttribute`` 申请 opt-in（见 :doc:`performance`）。

前文的矩阵转置示例（``examples/05_transpose.cu``）用的就是同样的 padding 技巧：``tile[TILE][TILE + 1]``。

event
------------

CUDA event 可以用于同步（CPU/GPU、流之间），也可以用来统计 GPU 上某个任务或代码段的运行时间。它记录在 stream 上，属于异步操作，必须等待事件完成后才能读取时间：

.. code-block:: cuda

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    kernel<<<grid, block>>>(...);
    cudaEventRecord(stop);

    // 等待 stop 事件完成，再统计 start 到 stop 之间的耗时
    cudaEventSynchronize(stop);

    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

计时前通常先执行一次预热，避免首次 launch 和缓存未命中影响结果；统计较短 kernel 时可以循环多次后取平均值。完整示例见 ``examples/03_event_timing.cu``。

参考：https://www.bbsmax.com/A/mo5k6k1LJw/

stream
------------

CUDA stream 用来管理执行单元的并发操作：同一个 stream 内的操作按序执行，不同 stream 之间的操作可以并发。前面的 block 和 thread 用于 kernel 内的并行，stream 则用于任务级并行。

由于异构计算的硬件特性，CUDA 中以下操作是相互独立的：

+ 主机端上的计算
+ 设备端的计算（核函数）
+ 数据从主机和设备间相互拷贝
+ 数据从设备内拷贝或转移
+ 数据从多个 GPU 设备间拷贝或转移

针对这种互相独立的硬件架构，CUDA 使用多流作为一种高并发的方案：把一个大任务中的上述几部分拆分开，放到多个流中，每次只对一部分数据进行拷贝、计算和回写，并把这个流程做成流水线。因为数据拷贝不占用计算资源，计算不占用数据拷贝的总线（Bus）资源，因此计算和数据拷贝完全可以并发执行。将数据拷贝和函数计算重叠起来，形成流水线，能获得非常大的性能提升。

通过使用 stream，可以实现：

+ 多个 kernel 的并发
+ kernel 计算和数据拷贝的重叠
+ CPU 和 GPU 的并发
+ 多 GPU 的并发

示例：把数据分成四块，在四个 stream 中分别执行 H2D 拷贝、kernel 计算和 D2H 拷贝。主机端缓冲区需要使用 ``cudaMallocHost`` 分配 page-locked 内存，异步拷贝才能真正与计算重叠：

.. code-block:: cuda

    cudaStream_t streams[4];
    for (int i = 0; i < 4; ++i) {
        cudaStreamCreate(&streams[i]);
    }

    for (int i = 0; i < 4; ++i) {
        size_t offset = static_cast<size_t>(i) * chunk;
        cudaMemcpyAsync(d_in + offset, h_in + offset, chunk_bytes,
                        cudaMemcpyHostToDevice, streams[i]);
        scale_kernel<<<grid, block, 0, streams[i]>>>(d_in + offset,
                                                     d_out + offset, chunk);
        cudaMemcpyAsync(h_out + offset, d_out + offset, chunk_bytes,
                        cudaMemcpyDeviceToHost, streams[i]);
    }

    // 等待所有 stream 完成后再读取主机结果
    for (int i = 0; i < 4; ++i) {
        cudaStreamSynchronize(streams[i]);
        cudaStreamDestroy(streams[i]);
    }

完整可运行示例见 ``examples/04_streams_pipeline.cu``。

在 CUDA 7 之前，没有显式指定流会隐式使用一个空流（默认流），它要同步设备上的所有操作。一个设备会产生一个空流：其它流的工作完成之后空流的工作才能开始，空流工作完成后其它流才能开始。CUDA 7 增加了特性，可以选择每个主机线程使用独立的空流，避免原来默认流的隐式同步：

#. 方法 1：编译选项

   .. code-block:: bash

       nvcc --default-stream per-thread ...

#. 方法 2：在 include CUDA 头文件前定义宏

   .. code-block:: c++

       #define CUDA_API_PER_THREAD_DEFAULT_STREAM
       #include <cuda_runtime.h>

参考：

+ https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
+ https://lulaoshi.info/gpu/python-cuda/streams.html

CUDA intrinsics
---------------

CUDA intrinsics 可以方便地实现一些常用操作，如 fp16/bf16 类型的数学函数、SIMD 指令（如 ``__hadd2``、``__hfma2``）等。例如对 ``__half2`` 做逐元素加法：

.. code-block:: cuda

    #include <cuda_fp16.h>

    __global__ void h2add(const __half2* a, const __half2* b, __half2* c, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            c[i] = __hadd2(a[i], b[i]);
        }
    }

参考：

+ https://ion-thruster.medium.com/an-introduction-to-writing-fp16-code-for-nvidias-gpus-da8ac000c17f
+ https://docs.nvidia.com/cuda/cuda-math-api/index.html

Tensor Core
------------

Tensor Core 对外的 warp 级编程接口是 WMMA（Warp Matrix Multiply-Accumulate），文档见 https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/ 。WMMA 以 ``16×16×16`` 的分片（fragment）为单位执行矩阵乘累加，要求矩阵维度是 16 的倍数。

下面的 kernel 计算行主序的 ``C = A * B``，A 为 M×K 的 ``half``，B 为 K×N 的 ``half``，C 为 M×N 的 ``float``。完整示例（含 CPU 结果校验）见 ``examples/07_matmul_wmma.cu``：

.. code-block:: cuda

    #include <cuda_fp16.h>
    #include <mma.h>

    namespace wmma = nvcuda::wmma;

    constexpr int WM = 16;
    constexpr int WN = 16;
    constexpr int WK = 16;

    __global__ void wmma_matmul(const half* a, const half* b, float* c,
                                int m, int n, int k) {
        wmma::fragment<wmma::matrix_a, WM, WN, WK, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WM, WN, WK, half, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, WM, WN, WK, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        int tile_row = blockIdx.y * WM;
        int tile_col = blockIdx.x * WN;
        for (int t = 0; t < k; t += WK) {
            // ldm 是行主序矩阵的 leading dimension：A 为 K，B 为 N
            wmma::load_matrix_sync(a_frag, a + tile_row * k + t, k);
            wmma::load_matrix_sync(b_frag, b + t * n + tile_col, n);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(c + tile_row * n + tile_col, c_frag, n,
                                wmma::mem_row_major);
    }

    // 主机侧启动：每个 block 一个 warp，负责一个 16×16 的输出分块
    dim3 grid(n / WN, m / WM);
    wmma_matmul<<<grid, 32>>>(d_a, d_b, d_c, m, n, k);
    cudaDeviceSynchronize();  // 同步完成后再把结果拷贝回主机

使用 WMMA 时需要注意：

+ ``load_matrix_sync`` 的最后一个参数是矩阵的 leading dimension，行主序下 A 是 K、B 是 N，传错会得到错误结果
+ 矩阵维度必须是 16 的倍数，且每个 warp 负责一个 16×16 的输出分块
+ kernel launch 是异步的，D2H 拷贝前要有正确的同步
+ WMMA 是较早期的 Tensor Core 接口；在新架构上还可以使用更底层的 ``mma`` PTX 指令（支持更大分块和混合精度），以及 TMA、WGMMA 等特性
