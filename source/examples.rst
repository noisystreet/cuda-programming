示例程序
============

本章示例源码位于仓库根目录的 ``examples/`` 下，均包含错误检查和结果校验，可直接编译运行：

.. code-block:: bash

    make -C examples        # 编译全部示例，产物在 examples/bin/ 下
    make -C examples run    # 依次运行全部示例
    make -C examples clean  # 清理编译产物

示例统一按 C++20 编写，输出用 ``std::cout << std::format(...)`` 而不是 ``printf`` ，格式串里的占位符是 ``{}`` （如 ``{:8.3f}`` 表示宽度 8、保留 3 位小数），参数类型由编译器检查，写错直接编译失败。唯一的例外是 kernel 内部：设备侧没有 ``std::format`` 和 ``std::cout`` ，那里仍然用 CUDA 自带的 ``printf`` （见 ``01_hello.cu`` ）。

示例一览
------------

下表是全部示例的索引。标"本章"的在本章展开讲解，其余的放在对应专题章节里——那里有机制解释和完整的性能数据：

.. list-table::
   :header-rows: 1

   * - 文件
     - 内容
     - 详细讨论
   * - ``01_hello.cu``
     - 查询设备信息并启动第一个 kernel
     - :doc:`basics`
   * - ``02_vector_add.cu``
     - 向量加法：线程索引与边界检查
     - 本章
   * - ``03_event_timing.cu``
     - 用 event 统计 kernel 耗时
     - :doc:`async`
   * - ``04_streams_pipeline.cu``
     - 单流 vs 4 流流水线
     - :doc:`async`
   * - ``05_transpose.cu``
     - 矩阵转置：朴素 vs shared memory 分块
     - :doc:`performance`
   * - ``06_matmul_tiled.cu``
     - 分块矩阵乘
     - 本章
   * - ``07_matmul_wmma.cu``
     - WMMA 实现 Tensor Core 矩阵乘
     - :doc:`advanced`
   * - ``08_warp_divergence.cu``
     - warp 分歧：两条分支被串行执行
     - :doc:`basics`
   * - ``09_reduction.cu``
     - 归约的三种写法
     - 本章
   * - ``10_atomics.cu``
     - 直方图的原子竞争与 shared 私有化
     - 本章
   * - ``11_bank_conflict.cu``
     - bank conflict 与 padding 的效果
     - :doc:`performance`
   * - ``12_driver_api.cu``
     - Driver API：context / module / 运行时加载 cubin
     - :doc:`api`
   * - ``13_grid_stride.cu``
     - grid-stride loop 与 ``float4`` 向量化
     - 本章
   * - ``14_memory_fence.cu``
     - ``__threadfence`` 与单段式归约
     - 本章、:doc:`memory_model`
   * - ``15_warp_primitives.cu``
     - warp 聚合直方图与前缀和
     - 本章
   * - ``16_launch_overhead.cu``
     - kernel launch 的主机侧开销
     - :doc:`performance`
   * - ``17_cuda_graph.cu``
     - CUDA Graph 录制与重放
     - :doc:`async`
   * - ``18_ptx_intrinsics.cu``
     - 特殊寄存器、inline PTX、``cp.async``
     - :doc:`advanced`
   * - ``19_tensorcore_tf32.cu``
     - FP32 / TF32 / FP16 的精度与吞吐对照
     - :doc:`advanced`
   * - ``20_multi_gpu.cu``
     - 设备枚举、P2P、跨卡拷贝
     - :doc:`advanced`
   * - ``21_stream_priority.cu``
     - 跨流 event 依赖与流优先级
     - :doc:`async`
   * - ``22_cublas_gemm.cu``
     - cuBLAS GEMM：FP32 与 TF32 对照
     - :doc:`libraries`
   * - ``23_cub_and_thrust.cu``
     - CUB 的 reduce/scan/sort 与 Thrust 对照
     - :doc:`libraries`
   * - ``24_unified_memory.cu``
     - 统一内存的页错误、prefetch 与 advise
     - :doc:`memory_management`
   * - ``25_malloc_async.cu``
     - ``cudaMallocAsync`` 内存池的分配开销
     - :doc:`memory_management`

另外 ``driver_kernel.cu`` 只编成 cubin，供 ``12_driver_api`` 在运行时加载，本身不是独立示例。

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

注意每次迭代末尾的 ``__syncthreads()`` 不能省略，否则下一轮加载会覆盖其他线程尚未读完的 shared memory 数据。在 RTX 4060 上以 512×512×512 测试，该实现相对朴素实现约有明显加速；想再往上走，要么用 Tensor Core（见 :doc:`advanced` 的 Tensor Core 一节），要么直接用 cuBLAS（见 :doc:`libraries` ）——手写分块在 512³ 上约 1.02 TFLOPS，cuBLAS 是 7.26 TFLOPS。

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

想省掉手写这一步，CUB 的 ``DeviceReduce`` 是现成的（见 :doc:`libraries` ，16M int 求和 0.311 ms）。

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

launch 开销
----------------

一次 launch 的提交开销与 kernel 工作量无关，kernel 越短它占比越高。``examples/16_launch_overhead.cu`` 分别测了主机提交耗时与连续 launch 的平均耗时，并对比"多次 launch"与"一次 launch"：

.. literalinclude:: ../examples/16_launch_overhead.cu
   :language: cuda
   :start-at: // 主机侧提交耗时
   :end-before: int main()

本机（CUDA 13.4 + 595 驱动）实测：空 kernel 约 1.2 µs/次，单 block 小 kernel 约 1.4 µs/次；同样 4096 个 block 的工作量，拆成 4096 次 launch 要 5.902 ms，合并成 1 次只要 0.005 ms。判据与用法见 :doc:`performance` 的 kernel launch 开销一节；把固定序列压成一次提交的做法见 :doc:`async` 的 CUDA Graph 一节。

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

内联 PTX、Tensor Core 与多 GPU
----------------------------------

这三个主题的示例（``18_ptx_intrinsics.cu`` 、``19_tensorcore_tf32.cu`` 、``20_multi_gpu.cu`` ）在本章只做索引，展开讲解放在 :doc:`advanced` ：

+ ``18_ptx_intrinsics.cu`` 用 ``%smid`` / ``%clock64`` 读特殊寄存器，用 inline PTX 手写 ``shfl.sync.down.b32`` 并与内建函数逐位比对，再用 ``cp.async`` 把 global 数据异步搬进 shared。机制与实测见 :doc:`advanced` 的 PTX 与内联汇编一节
+ ``19_tensorcore_tf32.cu`` 在同一份输入上跑 FP32（CUDA core 分块）、TF32（WMMA）、FP16（WMMA）三条路径，以 CPU 双精度结果为基准统计误差：0.264 / 0.073 / 0.051 ms，1.02 / 3.69 / 5.31 TFLOPS，最大相对误差 4.4e-07 / 3.9e-05 / 3.9e-05。精度谱系与"什么时候值得用"见 :doc:`advanced` 的 Tensor Core 一节，生产级替代方案见 :doc:`libraries` 的 cuBLAS 一节
+ ``20_multi_gpu.cu`` 枚举设备、打印 P2P 能力矩阵，在双卡机器上做跨卡拷贝校验与带宽测量（单卡机器自动跳过跨卡部分并照常返回 ``PASS`` ）。拓扑解读、跨卡同步与 NCCL 见 :doc:`advanced` 的多 GPU 编程一节

事件计时、多流流水线、流优先级、CUDA Graph 的示例在 :doc:`async` ；统一内存与内存池的示例在 :doc:`memory_management` ；cuBLAS、CUB、Thrust 的示例在 :doc:`libraries` 。
