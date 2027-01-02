示例程序
============

本章示例源码位于仓库根目录的 ``examples/`` 下，均包含错误检查和结果校验，可直接编译运行：

.. code-block:: bash

    make -C examples        # 编译全部示例，产物在 examples/bin/ 下
    make -C examples run    # 依次运行全部示例
    make -C examples clean  # 清理编译产物

数组相加
------------

向量加法演示最基本的线程索引计算、边界检查和主机/设备间数据传输。完整代码见 ``examples/02_vector_add.cu``，核心 kernel 只做一件事：算出全局线程号，越界就退出。

.. literalinclude:: ../examples/02_vector_add.cu
   :language: cuda
   :start-at: __global__ void vec_add
   :end-before: int main()

主机侧按元素总数向上取整算出 block 数，再启动 kernel：

.. literalinclude:: ../examples/02_vector_add.cu
   :language: cuda
   :start-at: const int block = 256;
   :end-before: CUDA_CHECK_LAST();

主机侧调用顺序为：``cudaMalloc`` 分配设备内存 → ``cudaMemcpy`` 拷贝输入 → 启动 kernel → ``cudaDeviceSynchronize`` （或隐式同步的 ``cudaMemcpy`` ）等待完成 → 拷贝结果回主机 → ``cudaFree`` 释放。

访存带宽：grid-stride 与向量化
----------------------------------

数组相加这类 kernel 的瓶颈在显存带宽而不是计算，写法差别直接反映在 GB/s 上。``examples/13_grid_stride.cu`` 在同一份 16M 元素的数据上对比三种写法：

+ 一次性覆盖：线程数等于元素数，grid = 65536
+ grid-stride loop：grid 固定为"SM 数 × 每 SM 驻留 block 数"，与数据规模无关
+ grid-stride + ``float4`` ：每个线程一次搬运 16 字节

第二种（grid-stride loop）和第三种（``float4`` 向量化）的 kernel 如下，第一种与前面的 ``vec_add`` 结构相同：

.. literalinclude:: ../examples/13_grid_stride.cu
   :language: cuda
   :start-at: // 2. grid-stride loop
   :end-before: // 3. 在 grid-stride

向量化版本把"每个线程处理一个 float"换成"每次搬运 4 个 float"，循环结构与 grid-stride 完全一致：

.. literalinclude:: ../examples/13_grid_stride.cu
   :language: cuda
   :start-at: // 3. 在 grid-stride
   :end-before: // 对同一份输入依次跑多次

程序会打印每种写法的 grid、耗时和带宽（``12 * n / 耗时``，因为每个元素读 x、读 y、写 y）。grid 一栏能直接看出 65536 与 144 的差别；最后一行的 ``verify float4: PASS`` 校验向量化版本的结果。在 RTX 4060 Laptop 上实测，三种写法的带宽分别约为 197 / 201 / 206 GB/s —— 都只有显存带宽峰值（272 GB/s）的七成多，说明这个 kernel 已经被带宽卡住，换写法只能在几个百分点上打转。

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

注意 ``float4`` 要求指针 16 字节对齐（``cudaMalloc`` 的返回值满足），且元素总数要是 4 的倍数，否则尾部元素会漏算。理论上限与优化思路见 :doc:`basics` 的 grid-stride 一节和 :doc:`performance` 的访存优化一节。

矩阵乘法
------------

朴素实现让每个线程计算输出矩阵的一个元素，但重复从全局内存读取 A 和 B。分块（tiling）实现让一个 block 协作把数据分块加载到 shared memory，再在片上复用，示例见 ``examples/06_matmul_tiled.cu``，分块尺寸 ``TILE`` 取 16：

.. literalinclude:: ../examples/06_matmul_tiled.cu
   :language: cuda
   :start-at: __global__ void matmul_tiled
   :end-before: int main()

注意每次迭代末尾的 ``__syncthreads()`` 不能省略，否则下一轮加载会覆盖其他线程尚未读完的 shared memory 数据。在 RTX 4060 上以 512×512×512 测试，该实现相对朴素实现约有明显加速；Tensor Core 实现见 :doc:`advanced`。

归约
------------

归约（reduction）把一组数据汇总成一个值，求和、求最值、求均方根都属于这一类。它是并行程序的第二个通用模式（第一个是矩阵式的逐元素并行），难点在于 **跨线程合并结果**。

``examples/09_reduction.cu`` 用同一份 16M 元素的输入实现了三种写法：

**1. shared memory 树形归约**

每个 block 先把数据读进 shared memory，再按一半的步长两两相加，每轮之间 ``__syncthreads()``：

.. literalinclude:: ../examples/09_reduction.cu
   :language: cuda
   :start-at: // 经典写法
   :end-before: // 更快的写法

把步长从 ``blockDim.x / 2`` 开始递减，而不是从 1 开始递增，是为了让活跃线程在头几轮就集中在同一批 warp 上，减少空转的 warp 数。

**2. warp shuffle 归约**

一个 block 有 8 个 warp，前 5 轮归约完全可以留在寄存器里做，用 ``__shfl_down_sync`` 直接把相邻 lane 的值取过来，最后只让第一个 warp 把 8 个部分和再归约一次：

.. literalinclude:: ../examples/09_reduction.cu
   :language: cuda
   :start-at: // 更快的写法
   :end-before: // 收尾：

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

.. literalinclude:: ../examples/14_memory_fence.cu
   :language: cuda
   :start-at: // 单段式：
   :end-before: // 对同一份输入依次跑多次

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

``atomicCAS`` 是实现自定义原子的基础，例如用位运算实现没有现成接口的原子操作（下面只是示意片段，示例目录里没有对应文件）：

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

第二种写法的 kernel 如下：

.. literalinclude:: ../examples/10_atomics.cu
   :language: cuda
   :start-at: // 先用 shared memory 做每个 block
   :end-before: template <typename Launch>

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

聚合的实现如下，四个原语各司其职：

.. literalinclude:: ../examples/15_warp_primitives.cu
   :language: cuda
   :start-at: // 先用 __match_any_sync
   :end-before: // 用 __shfl_up_sync

效果是把"每个线程一次原子加"压缩成"每个 warp 每个 bin 一次原子加"，冲突越集中在少数 bin 上收益越大。示例把 bin 数取成 8，让同一个 warp 里大量 lane 命中同一个 bin，然后和朴素写法并排计时，并逐 bin 校验结果。RTX 4060 Laptop 上 16M 元素实测：朴素写法约 1.88 ms，warp 聚合约 0.50 ms，约 3.8 倍。

.. tip::

   这个优化对 bin 数很敏感。把 bin 数改成 256 后，同一 warp 内命中同一个 bin 的 lane 只剩两三个，聚合省下的原子操作抵不过多出来的三条 warp 原语，实测两种写法基本持平（都约 3.5 ms）。所以先判断冲突是否真的存在，再决定要不要聚合。

同一个文件里还有一个 ``__shfl_up_sync`` 的前缀和示例：每个 lane 从左边相邻 lane 取值累加，经过 5 轮就能得到 warp 内的完整前缀和，全程不碰 shared memory：

.. literalinclude:: ../examples/15_warp_primitives.cu
   :language: cuda
   :start-at: // 用 __shfl_up_sync
   :end-before: template <typename Launch>

两点约束：

+ Volta 之后，warp 原语的 mask 必须写"实际参与的 lane"。示例里的循环条件按 block 统一，所有 lane 都会参与；如果部分线程已经 ``return``，写死 ``0xffffffffu`` 就是未定义行为
+ ``__match_any_sync`` / ``__match_all_sync`` 需要 sm_70 及以上；``__shfl_*_sync``、``__ballot_sync`` 在更老的架构上也能用，但 mask 会被忽略

原语清单、内存序以及 mask 的完整规则见 :doc:`memory_model`。

event
------------

CUDA event 可以用于同步（CPU/GPU、流之间），也可以用来统计 GPU 上某个任务或代码段的运行时间。它记录在 stream 上，属于异步操作，必须等待事件完成后才能读取时间。``examples/03_event_timing.cu`` 先预热一次，再循环 20 次取平均：

.. literalinclude:: ../examples/03_event_timing.cu
   :language: cuda
   :start-at: cudaEvent_t start;
   :end-before: CUDA_CHECK(cudaFree(d_x));

计时前通常先执行一次预热，避免首次 launch 和缓存未命中影响结果；统计较短 kernel 时可以循环多次后取平均值。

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

.. literalinclude:: ../examples/04_streams_pipeline.cu
   :language: cuda
   :start-at: cudaStream_t streams[num_streams];
   :end-before: bool ok = true;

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

launch 开销
----------------

一次 launch 的提交开销与 kernel 工作量无关，kernel 越短它占比越高。``examples/16_launch_overhead.cu`` 分别测了主机提交耗时与连续 launch 的平均耗时，并对比"多次 launch"与"一次 launch"：

.. literalinclude:: ../examples/16_launch_overhead.cu
   :language: cuda
   :start-at: // 主机侧提交耗时
   :end-before: int main()

本机（CUDA 13.4 + 595 驱动）实测：空 kernel 约 1.2 µs/次，单 block 小 kernel 约 1.4 µs/次；同样 4096 个 block 的工作量，拆成 4096 次 launch 要 5.902 ms，合并成 1 次只要 0.005 ms。判据与用法见 :doc:`performance` 的 kernel launch 开销一节。

CUDA Graph
----------------

固定序列的 launch 可以录成图后重放，把 N 次提交压成 1 次。``examples/17_cuda_graph.cu`` 用 8 个 stage 的序列对比逐个 launch 与 graph 重放，并逐元素校验两者结果一致：

.. literalinclude:: ../examples/17_cuda_graph.cu
   :language: cuda
   :start-at: // 图方式：
   :end-before: double time_ms(

本机实测（8 stage × 200 轮）：逐个 launch 4.707 ms，graph 重放 3.848 ms，约 1.22x；摊到每次 kernel launch 是 2.94 µs → 2.41 µs。概念、约束与适用场景见 :doc:`advanced` 的 CUDA Graph 一节。

CUDA intrinsics
---------------

CUDA intrinsics 可以方便地实现一些常用操作，如 fp16/bf16 类型的数学函数、SIMD 指令（如 ``__hadd2``、``__hfma2``）等。例如对 ``__half2`` 做逐元素加法（下面只是示意片段，示例目录里没有对应文件）：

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

内联 PTX
-------------

``examples/18_ptx_intrinsics.cu`` 演示三类 C++ 层拿不到的 PTX 能力，并对结果做校验：

+ 用 ``%smid`` / ``%laneid`` / ``%clock64`` 读特殊寄存器，确认 lane 号与 SM 编号的取值
+ 用 inline PTX 的 ``shfl.sync.down.b32`` 手写 warp 归约，与 ``__shfl_down_sync`` 逐位比对
+ 用 ``cp.async`` 把 global 数据异步搬进 shared，与普通 ``ld``/``st`` 拷贝对照

特殊寄存器部分：

.. literalinclude:: ../examples/18_ptx_intrinsics.cu
   :language: cuda
   :start-at: // 读特殊寄存器
   :end-before: // 用 inline PTX 的 shfl.sync.down.b32

warp 归约的两种写法（内建函数与手写 PTX）结果必须完全一致，这也是验证 inline PTX 写对没有的最省事办法：

.. literalinclude:: ../examples/18_ptx_intrinsics.cu
   :language: cuda
   :start-at: // 用 inline PTX 的 shfl.sync.down.b32
   :end-before: __device__ __forceinline__ int warp_reduce_builtin

``cp.async`` 部分：

.. literalinclude:: ../examples/18_ptx_intrinsics.cu
   :language: cuda
   :start-at: // 用 cp.async 把 global 数据搬进 shared
   :end-before: // 对照用的普通拷贝

本机实测（64 MB 的 ``float4`` 数据，144 个 block）：``cp.async`` 0.670 ms / 200.4 GB/s，普通 ``ld``/``st`` 0.673 ms / 199.5 GB/s。两者持平是正常的——示例"搬完立刻用"，异步性被 ``wait_group 0`` 抵消了，收益要靠多阶段流水才能体现。机制、约束与流水线写法见 :doc:`advanced` 的 cp.async 一节。

Tensor Core 精度对照
--------------------------

``examples/19_tensorcore_tf32.cu`` 在同一份输入上跑 FP32（CUDA core 分块）、TF32（WMMA）、FP16（WMMA）三条路径，以 CPU 双精度结果为基准统计误差：

+ FP32 路径：耗时 0.264 ms，1.02 TFLOPS，最大相对误差 4.4e-07
+ TF32 路径：耗时 0.073 ms，3.69 TFLOPS，最大相对误差 3.9e-05
+ FP16 路径：耗时 0.051 ms，5.31 TFLOPS，最大相对误差 3.9e-05（与 TF32 逐位相同）

测试条件是 M=N=K=512、RTX 4060 Laptop、20 次取平均。TF32 与 FP16 误差一致不是巧合：两者的有效位都是 11 位，输入量化到同一批数、又都用 FP32 累加，区别只在数值范围。TF32 版本的核心循环：

.. literalinclude:: ../examples/19_tensorcore_tf32.cu
   :language: cuda
   :start-at: // FP32 输入、TF32 运算
   :end-before: template <typename Launch>

注意分片形状退化为 ``16×16×8``，且载入后必须显式调用 ``wmma::__float_to_tf32`` 舍掉尾数。三个路径的完整实现、精度谱系与"什么时候值得用"见 :doc:`advanced` 的 Tensor Core 一节。

多 GPU
------------

``examples/20_multi_gpu.cu`` 枚举设备、打印 P2P 能力矩阵，并在双卡机器上做跨卡拷贝校验与带宽测量；单卡机器会自动跳过跨卡部分并照常返回 ``PASS``：

.. literalinclude:: ../examples/20_multi_gpu.cu
   :language: cuda
   :start-at: // 1. 枚举设备
   :end-before: if (count < 2) {

开启 peer access 是 **单向** 的，两个方向要各开一次：

.. literalinclude:: ../examples/20_multi_gpu.cu
   :language: cuda
   :start-at: // 2. 双向开启 peer access
   :end-before: // 3. 跨卡拷贝

跨卡拷贝容易踩的坑是发起位置：``cudaMemcpyPeerAsync`` 的 stream 必须是 **目标设备** 上的流。

.. literalinclude:: ../examples/20_multi_gpu.cu
   :language: cuda
   :start-at: // 3. 跨卡拷贝
   :end-before: const float ms = time_ms(copy);

本机只有一张卡，输出为 ``visible devices: 1`` / ``peer from 0: 0`` / ``single GPU: peer-copy path skipped``。拓扑解读、跨卡同步与 NCCL 的用法见 :doc:`advanced` 的多 GPU 编程一节。
