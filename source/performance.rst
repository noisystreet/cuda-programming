性能分析与常用库
====================

CUDA程序性能分析和优化
--------------------------

性能优化的通用流程是：先保证结果正确（可用 ``compute-sanitizer`` 检查越界和竞态），再通过计时和 profiler 找到瓶颈，针对瓶颈做单项改动，最后用同样的方法验证收益，避免凭感觉优化。

程序耗时统计
````````````````````````````````````````````````````````````````

kernel launch 本身是异步的，直接在主线程里用 ``std::chrono`` 包住 launch 只能测到 CPU 提交任务的时间。常用的 GPU 计时方式有两种：

+ 在 GPU 任务前后插入 ``cudaDeviceSynchronize()`` 或 ``cudaStreamSynchronize()``，再在主机侧计时（简单，但会引入同步开销）
+ 使用 CUDA event 记录在 stream 上，再用 ``cudaEventElapsedTime`` 读取时间（推荐，精度更高且支持异步流）

使用 event 计时的典型写法：

.. code-block:: cuda

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    kernel<<<grid, block>>>(...);          // 预热一次
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        kernel<<<grid, block>>>(...);
    }
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);            // 必须等事件完成
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    // 平均耗时 = ms / iters

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

注意事项：

+ 计时前先预热，避免首次 launch、模块加载和缓存未命中的影响
+ 短 kernel 单次计时误差较大，通常循环多次取平均值
+ ``cudaEventElapsedTime`` 的分辨率约为 0.5 微秒，极短 kernel 需要多次累加测量
+ 完整示例见 ``examples/03_event_timing.cu``

使用shared memory
````````````````````````````````````````````````````````````````

`CUDA shared memory is a type of memory accessible to all threads within the same block. It resides on the GPU chip itself, making it significantly faster to access compared to off-chip global memory.`

`Shared Memory shares on-chip storage with the L1 cache. But Shared memory is explicitly controlled by the programmer and used for inter-thread communication and data sharing, while the L1 cache is managed by the GPU hardware and helps improve memory access latency and bandwidth by caching data and instructions fetched from global memory.`

shared memory 的作用域是同一个 block，生命周期与 block 相同。使用要点：

+ 静态分配：在 kernel 内声明 ``__shared__ float tile[TILE][TILE];``
+ 动态分配：声明 ``extern __shared__ float smem[];``，启动 kernel 时在第三个参数指定字节数，如 ``kernel<<<grid, block, bytes>>>(...)``
+ 访问共享内存前必须用 ``__syncthreads()`` 保证数据写入完成；分块循环中也要在下一轮覆盖前再次同步
+ shared memory 和寄存器共同限制 occupancy，分配过多会降低 SM 上并发驻留的 block 数
+ 同一个 warp 访问不同 bank 的地址可并行完成；如果多个线程访问同一 bank 的不同地址会产生 bank conflict。对二维数组按行宽加 1 的 padding（如 ``tile[TILE][TILE + 1]``）可以打散转置等场景下的冲突

可以通过打印 ``cudaDeviceProp`` 结构体的 ``sharedMemPerBlock`` 成员来获取每个 block 可用的 shared memory 容量，如对于 NVIDIA GeForce RTX 4060 其默认大小为 48KB。较大的动态 shared memory 需要通过 ``cudaFuncSetAttribute`` 申请 opt-in。

实际效果对比示例：

+ ``examples/05_transpose.cu``：朴素转置与 shared memory 分块转置（含 padding 消除 bank conflict）的耗时对比
+ ``examples/06_matmul_tiled.cu``：shared memory 分块矩阵乘法与朴素矩阵乘法

参考：

#. https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory-8-x
#. https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/
#. https://medium.com/@fatlip/cuda-shared-memory-23cd1a0d4e39

访存优化：合并、向量化与带宽上限
````````````````````````````````````````````````````````````````

大部分 kernel 在优化前就已经是访存带宽受限的，这时换算法不如把访存做对。第一步是算清楚"离带宽上限还有多远"：以 ``y = a * x + y`` 为例，每个元素读 ``x`` 、读 ``y`` 、写 ``y`` ，共 12 字节访存，于是

.. code-block:: bash

    有效带宽 = 12 * n / 耗时

把这个数和 ``bandwidthTest`` 的 D2D 结果（或 ncu 的 SpeedOfLight 里 memory throughput）对比。已经达到峰值 80% 以上，说明是带宽受限，继续优化计算没有意义；只有三四成，才是访存模式有问题。

**合并访存是前提**。一个 warp 的 32 个 lane 访问连续地址时，只需要一次 128 字节的事务；如果每个 lane 的步长是 32 个元素，同样的数据量就要拆成 32 次事务，带宽利用率直接掉到 1/32。这就是为什么大多数 kernel 都应该让 ``threadIdx.x`` 对应最内层、最连续的维度。

**向量化访存是进一步的加速手段**。让每个线程一次搬运 16 字节（``float4`` / ``int4`` ），指令数降到四分之一，访存请求也更少：

.. code-block:: cuda

    __global__ void scale_vec4(float a, const float4* __restrict__ in,
                               float4* __restrict__ out, int n4) {
        const int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            float4 v = in[i];
            v.x *= a;
            v.y *= a;
            v.z *= a;
            v.w *= a;
            out[i] = v;
        }
    }

主机侧把指针重新解释即可，``cudaMalloc`` 的返回值至少 256 字节对齐，满足 16 字节的要求：

.. code-block:: cuda

    const float4* d_in4 = reinterpret_cast<const float4*>(d_in);
    scale_vec4<<<grid, block>>>(a, d_in4, d_out4, n / 4);

几个容易踩的坑：

+ ``float3`` 是 12 字节，不是 2 的幂，无法生成 16 字节的向量访存，遍历三维数据时也不连续，不要用它做向量化
+ 用 ``double2`` （16 字节）或 ``int4`` 时同样要保证对齐；对结构体数组要显式 ``alignas(16)``
+ 结构体数组（AoS）会把一个元素的多个字段打包在一起，warp 访问时步长不是 4 字节，无法合并。改成结构体数组到数组（SoA），或者干脆拆成多个数组
+ 元素总数不是 4 的整数倍时，要么单独处理尾巴，要么让 kernel 用 ``if (i < n4)`` 之外再补一个标量循环

三段式优化在同一份数据上的效果可以直接跑出来：

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

``examples/13_grid_stride.cu`` 对比一次性覆盖、grid-stride、grid-stride + ``float4`` 三种写法，并打印各自的 GB/s。RTX 4060 Laptop 上 16M 元素的实测约为 197 / 201 / 206 GB/s：前两者基本持平（带宽已经用满，grid 开多大并不影响结果），``float4`` 只多出 3% 左右。三者都只有 272 GB/s 峰值的七成多，瓶颈在带宽本身而不是指令数；如果连三四成都不到，问题多半在并行度不足或访存不合并，而不是缺向量化。

.. tip::

   向量化不改变访存总量，只是减少指令数、提高单次请求的字节数。如果 kernel 本来就被显存带宽卡住，它最多帮你把那几个百分点补齐；真正要提带宽，只能减少访存（复用、压缩、走 shared memory），或者换更快的存储层次。

性能分析工具:nsys 与 ncu
````````````````````````````````````````````````````````````````

``nvprof`` 已经废弃，新版本 CUDA 使用 ``nsys`` （Nsight Systems）和 ``ncu`` （Nsight Compute）分别做系统级时间线分析和单个 kernel 的深入分析。

**nsys：看时间线和整体开销**

.. code-block:: bash

    # 采集 CUDA API、kernel 和 NVTX 标记的时间线
    nsys profile --trace=cuda,nvtx,osrt -o profile ./app

    # 命令行查看统计信息
    nsys stats profile.nsys-rep

    # 用图形界面打开（可看到流并发、拷贝与计算重叠、CPU/GPU 间隙）
    nsys-ui profile.nsys-rep

然后在报告中检查 kernel 与 memcpy 是否重叠、是否存在过多的同步等待或 H2D/D2H 拷贝、CPU 侧是否有明显的提交间隙。

**ncu：看单个 kernel 的瓶颈**

.. code-block:: bash

    # 采集完整报告（SpeedOfLight、MemoryWorkloadAnalysis、Occupancy 等 section）
    ncu --set full -o report ./app

    # 只分析指定 kernel 的一次 launch
    ncu --kernel-name regex:matmul --launch-count 1 ./app

    # 直接查看关键指标
    ncu --metrics \
      sm__throughput.avg.pct_of_peak_sustained_elapsed,\
      gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
      sm__warps_active.avg.pct_of_peak_sustained_active \
      ./app

常用分析思路：

+ 先看 **SpeedOfLight**：计算吞吐和显存吞吐哪个接近上限
+ 计算受限时看指令混合、warp 停顿原因（stall reasons）和 Tensor Core 利用率
+ 访存受限时看 **MemoryWorkloadAnalysis**：全局访存是否合并、L1/L2 命中率和 bank conflict
+ 看 **Occupancy** 与资源限制（寄存器、shared memory、block 数），判断是否因资源占用过高导致延迟隐藏不足
+ ncu 需要重放 kernel，不适合直接分析超长 kernel 或交互式程序；可以先用 ``--launch-skip``、``--launch-count`` 缩小范围

参考：

#. https://docs.nvidia.com/nsight-systems/UserGuide/
#. https://docs.nvidia.com/nsight-compute/ProfilingGuide/#
#. https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html

其他常用库
--------------

cuDNN
````````````````````````````````````````````````````````````````

基本概念：

+ ``cudnn handle``：create/destroy，通常每个线程一个
+ ``tensor descriptor``：描述张量的维度、步长和数据类型，支持 3D、4D、5D、XYWZ 等
+ ``convolution/matmul descriptor``：描述算子参数
+ ``engine`` 与 ``execution plan``：后端为具体算子选择的执行实现

3D tensor 的 layout 为 BMN，B 为 batch size，b=1 时即 GEMM 操作。

4D tensor 的常用 layout 有 NCHW、NHWC、CHWN。

5D tensor 的常用 layout 有 NCDHW、NDHWC、CDHWN。

卷积：cuDNN 支持 NCHW、NHWC、NC/32HW32 等 layout。

matmul：使用 3 维 tensor（BMN），常见 layout 有：

+ Packed Row-major：dim ``[B,M,N]``，stride ``[MN, N, 1]``
+ Packed Column-major：dim ``[B,M,N]``，stride ``[MN, 1, M]``

Tensor Core 算子：卷积、RNN、Multi-Head Attention。

使用 Tensor Core 的一些注意点：

+ 避免大 padding 和大 filter 的组合，确保卷积操作符合 Tensor Core 的要求
+ 尽量把输入和 filter 转换为 NHWC，并把 channel 和 batch 补齐到 8 的倍数
+ 用户提供的 tensor、workspace 和 reserve space 需要按 128-bit 边界对齐，1024-bit 对齐可能获得更好的性能

精度：

FP16 数据下，Tensor Core 以 FP16 作为输入和输出，可以用 FP16 或 FP32 累加。如果最终需要 FP16 输出，会先以更高精度累加再转换，以减少精度损失。

Graph API：

cuDNN 的 Graph API 分为 frontend 和 backend：

#. `cuDNN frontend <https://github.com/NVIDIA/cudnn-frontend>`_：偏 C++ 的高层封装，推荐新代码使用
#. `cuDNN backend <https://docs.nvidia.com/deeplearning/cudnn/api/index.html#cudnn-backend-api>`_：底层 C API
#. `New features and application from cuDNN V8 <https://medium.com/@billchenxi/cudnn-v8-2020-4-8-gtc-5a86365d33c3>`_

重要概念：

+ ``operation`` 和 ``operation graph``
+ ``engine`` 和 ``engine config``
+ ``Heuristics`` 启发式搜索：给出针对给定 operation graph 的 engine config 列表，并按预期性能从高到低排序

cuDNN 文档：

+ https://docs.nvidia.com/deeplearning/cudnn/developer-guide/index.html
+ https://medium.com/@rohitdwivedula/minimal-cudnn-c-hello-world-example
+ https://github.com/tbennun/cudnn-training
+ https://pypi.org/project/cudnn-python-wrappers/
+ https://developer.nvidia.com/blog/cuda-graphs/
+ https://nvidia.github.io/cudnn-frontend/

cuBLAS
````````````````````````````````````````````````````````````````

文档：https://docs.nvidia.com/cuda/cublas

常用接口 ``cublasSgemm``：

.. code-block:: cuda

    cublasStatus_t cublasSgemm(cublasHandle_t handle,
                            cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k,
                            const float *alpha,
                            const float *A, int lda,
                            const float *B, int ldb,
                            const float *beta,
                            float *C, int ldc)

调用顺序一般为：``cublasCreate(&handle)`` → 准备设备端矩阵和标量参数 → 调用 ``cublasSgemm`` 等接口（配合 CUDA event 计时）→ ``cublasDestroy(handle)``。

注意：cuBLAS 中存储矩阵时用的是列主序（Column-major）格式。如果从 C++ 调用此接口时存储矩阵的数组是行主序，那么按常规 m、n、k 传入参数时，计算出来的是 C 的转置。行主序矩阵乘 ``C(m×n) = A(m×k) * B(k×n)`` 通常通过交换 A、B 并交换 m、n 来调用：

.. code-block:: cuda

    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                n, m, k,              // m、n 互换
                &alpha,
                d_B, n,               // A、B 互换，leading dimension 分别为 n、k
                d_A, k,
                &beta,
                d_C, n);

cuSparse
````````````````````````````````````````````````````````````````

cuSPARSE 是稀疏矩阵线性代数库，支持 COO、CSR、CSC、BSR 等稀疏存储格式，提供 SpMV、SpMM、SpGEMM、稀疏三角求解等操作。典型流程：``cusparseCreate`` 创建 handle → 创建稀疏矩阵描述符并设置格式、维度和指针 → 准备索引和值数组 → 调用具体算子 → 释放资源。

文档：https://docs.nvidia.com/cuda/cusparse/

Thrust
````````````````````````````````````````````````````````````````

Thrust 是一个基于 CUDA 的类似 C++ STL 的库，封装了各种常用的容器和算法，可以用接近 STL 的写法快速编写并行程序。

+ https://github.com/NVIDIA/thrust
+ https://thrust.github.io/
+ https://www.shuzhiduo.com/A/kmzLNoBY5G/
+ https://blog.csdn.net/Megvii_tech/article/details/122053556
