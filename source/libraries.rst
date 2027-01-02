常用库实战
================

前面几章的代码都是手写的：手写分块、手写归约、手写 warp 原语。这些练习的价值在于理解机制，但真正交付时，绝大部分"标准形状"的工作应该交给库。本章按"离应用的距离"由近到远讲四个库：cuBLAS（稠密线性代数，调一个函数）、CUB（设备级算法原语，调一个算法）、Thrust（STL 风格的并行算法）、CUTLASS（用模板拼一个 kernel）。前三个各配一个可编译运行的示例和实测数据，CUTLASS 因为不是 Toolkit 的一部分，用示意代码加取舍分析来说明。

先给一个数量级感受。``examples/19_tensorcore_tf32.cu`` 里手写的分块 FP32 GEMM 在 512³ 上跑到 1.02 TFLOPS，而 ``examples/22_cublas_gemm.cu`` 调 cuBLAS 做同样规模是 7.26 TFLOPS——**同样一颗芯片，7 倍差距**。这不是说手写没有意义（学习、定制融合、库覆盖不到的形状都需要手写），而是说：能用库的地方先确认库的收益，再决定要不要动手。

cuBLAS：稠密矩阵乘
----------------------

cuBLAS 是 BLAS 的 GPU 实现，最常用的是 ``cublasSgemm`` / ``cublasDgemm`` 这一组 ``<type>gemm`` ，以及带更多控制的 ``cublasGemmEx`` 和 ``cublasLtMatmul`` 。完整接口签名见 :doc:`appendix` 的 cuBLAS 一节，这里只讲实战要点。

**handle 与 stream**。所有调用都要传 ``cublasHandle_t`` ，它保存库的内部状态和绑定的 stream。默认绑在默认流上——如果在自己的 stream 上工作却忘了 ``cublasSetStream(handle, stream)`` ，kernel 会悄悄跑到另一条流上，结果是数据竞争或偶发的错值，而且没有任何报错。

**列主序是第一个坑**。cuBLAS 沿用 BLAS 的 Fortran 约定，矩阵按列主序存储；C++ 里的数组几乎都是行主序。行主序的 ``C(m×n) = A(m×k) * B(k×n)`` 要通过"交换 A、B 并交换 m、n"来调用：

.. literalinclude:: ../examples/22_cublas_gemm.cu
   :language: cuda
   :start-at: const float alpha = 1.0f;
   :end-before: // 双精度参考结果

注意 ``lda`` / ``ldb`` / ``ldc`` 也跟着换了：传的是 **该矩阵在自己内存布局里的行跨度**，不是"元素个数"。这一步写错不会报错，只会算出转置的结果，然后在校验时才炸。

**精度模式决定用不用 Tensor Core**。``cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)`` 之后，FP32 输入会被截成 TF32（10 位尾数）喂给 Tensor Core，默认模式下则走纯 FP32 的 CUDA core 路径。示例把两种模式并排测了一遍（512³，20 次取平均）：

.. list-table::
   :header-rows: 1

   * - 模式
     - 耗时
     - 算力
     - 最大相对误差
   * - FP32（默认）
     - 0.037 ms
     - 7.26 TFLOPS
     - 1.4e-07
   * - TF32（``CUBLAS_TF32_TENSOR_OP_MATH`` ）
     - 0.024 ms
     - 11.30 TFLOPS
     - 3.9e-05

误差那一列解释了为什么 TF32 不能随便开：相对误差从 1e-7 量级跳到 1e-5 量级，而这只是一次矩阵乘的误差，做上百层累积之后再放大多少倍要自己评估。示例里的校验阈值也是分开的（FP32 要求 1e-5 以内，TF32 只要 5e-3 以内），这份"两种精度各自的验收线"值得照抄进自己的测试。

其他几个实用点：

+ **固定结果可复现** （determinism）：同一份输入多次调用应当给出逐位相同的结果，cuBLAS 的多数 kernel 满足这一点，但换 handle 数、换 stream 并发度、换版本都可能变化。要求严格可复现时不开 ``CUBLAS_ATOMIC`` 类算法，并在 CI 里锁版本
+ **批量小矩阵** 用 ``cublasSgemmStridedBatched`` ，比循环调用快得多——一次 launch 处理一批，避免了每颗矩阵 1 µs 的提交开销（见 :doc:`performance` ）
+ **需要融合** （如 GEMM + bias + 激活）时先看 ``cublasLtMatmul`` ，它支持 epilogue 融合、混合精度和更细的 workspace 控制。深度学习框架里的 GEMM 基本都走这条路
+ 矩阵乘的 workspace 要自己给：``cublasSetWorkspace`` 或 ``cublasLtMatmul`` 的 workspace 参数，给得不合适会掉到慢算法上

.. admonition:: 列主序的年纪比 CUDA 还大
   :class: aside

   cuBLAS 的接口形状不是 NVIDIA 定的，而是继承自 BLAS 标准，那段历史在 :doc:`patterns` 的矩阵乘一节已经提过。值得在这里补的是两个后果：一是 ``m`` 、``n`` 、``k`` 的顺序、``lda`` 的语义、列主序的约定，都是从 Fortran 时代一路带过来的，不是 CUDA 时代的设计选择——所以"列主序是第一个坑"里那个坑，年纪比 CUDA 本身还大；二是 cuBLAS 闭源，不发布源码、随 Toolkit 分发、针对每一代架构单独调优，好处是同一份代码换到新卡上常常"免费变快"，代价是看不到它选了哪个 kernel，真要拆开只能走 ``cublasLtMatmul`` 的算法选择，或者换 CUTLASS 自己拼。

CUB：设备级算法原语
----------------------

CUB（CUDA UnBound）提供的正是前面手写过的那些东西——reduce、scan、sort、histogram、select——但是生产级实现：考虑了所有 warp 尺寸、寄存器压力、block 归约的多级流水。它分两层：

+ **device-wide**：``cub::DeviceReduce`` / ``DeviceScan`` / ``DeviceRadixSort`` 等，一次调用处理整个数组，内部自动决定 grid 尺寸和多阶段策略
+ **block-level / warp-level**：``cub::BlockReduce`` / ``BlockScan`` / ``WarpReduce`` 等，可以在自己的 kernel 里当积木用，替换掉手写的 shared memory 归约

device-wide 接口有个统一的模式：先问需要多少临时存储，再带缓冲调用。``examples/23_cub_and_thrust.cu`` 的归约部分：

.. literalinclude:: ../examples/23_cub_and_thrust.cu
   :language: cuda
   :start-at: // 1. CUB DeviceReduce::Sum
   :end-before: // 2. CUB DeviceScan::InclusiveSum

第一次用 ``nullptr`` 当前两块参数调用，只是为了把 ``temp_bytes`` 问出来；然后分配缓冲、真正执行。看着啰嗦，但它让调用者可以自己管理临时内存——省掉每次调用内部的 ``cudaMalloc`` 。

示例在同一份 16M 个 int 上跑了四个算法（20 次取平均）：

.. list-table::
   :header-rows: 1

   * - 算法
     - 耗时
     - 校验方式
   * - ``cub::DeviceReduce::Sum``
     - 0.311 ms
     - 与主机侧累加和逐位相等
   * - ``cub::DeviceScan::InclusiveSum``
     - 0.995 ms
     - 与主机侧前缀和逐个相等
   * - ``cub::DeviceRadixSort::SortPairs``
     - 4.981 ms
     - 非递减 + 元素总和不变
   * - ``thrust::sort`` （对比项）
     - 3.712 ms
     - ``thrust::is_sorted``

作为参照，手写的 warp shuffle 归约（``examples/09_reduction.cu`` ，16M 个 float）是 0.41 ms。类型不同（float 与 int）、实现不同，只能算同量级的对照——结论是 **手写能做到库的水平，但没必要**：CUB 的版本在任意数据规模、任意架构上都稳定，而手写版本往往只在测过的那个规模上好看。

两个使用 CUB 时容易踩的点：

+ **累加类型**。``DeviceReduce::Sum`` 的累加类型取自 **输出指针** 的类型，``DeviceScan::InclusiveSum`` 则取自输入类型。示例里 16M 个 0~63 的数求和已经超过 ``int`` 上限，所以 reduce 用 ``long long`` 输出、scan 用 ``long long`` 输出并把输入压到 ``0x3f`` 以内防止溢出。这类溢出不会报错，只会悄悄给出错的数
+ **排序是 radix sort，不是比较排序**。``DeviceRadixSort`` 按位排序，速度快但只支持整型和浮点（浮点用特定位翻转技巧），自定义比较函数要用 ``DeviceSegmentedRadixSort`` 或回到 Thrust/CUB 的 merge sort

CUB 随 CUDA Toolkit 一起发布，不需要额外的库：CUDA 13 起 CCCL（CUB + Thrust + libcu++）的头文件放在 ``/usr/local/cuda/include/cccl/`` 下，``#include <cub/cub.cuh>`` 直接可用，编译时不需要加任何 ``-l`` 参数。

.. admonition:: CUB 的来历与 CCCL 的合流
   :class: aside

   CUB 最初并不是随 Toolkit 分发的组件，而是 NVIDIA Research 的 Duane Merrill 做出来的独立库，名字是 CUDA UnBound 的缩写。它当年解决的问题正是前面手写过的那些：让 reduce、scan、sort 在任意 block 尺寸、任意架构上都稳，而不是只在作者测过的那一档数据上好看。

   有意思的是它后来反过来影响了 Thrust。Thrust 原本有一套自己的设备端算法实现，CUB 的 block 级与 warp 级原语成熟之后，两边开始共享同一层底层，再往后加入 libcu++，三个库被组织成 CCCL 一起维护。所以前面那句"Thrust 的 ``sort`` 底层调用的正是 CUB 的 radix sort"不是巧合，而是共享代码的直接结果。

   工程上的含义是：一旦用上 CUB，就同时继承了 Thrust 与 libcu++ 的演进路线，升级 Toolkit 时三个库一起动。排查性能或行为变化时，把版本放在一起看，比单独怀疑某个库靠谱。

Thrust：STL 风格的并行算法
------------------------------

Thrust 是"GPU 上的 STL"：``device_vector`` 相当于设备端容器，算法接口和 ``std::`` 一一对应（``thrust::sort`` / ``reduce`` / ``transform`` / ``copy_if`` / ``inclusive_scan`` ）。适合快速把已有的 CPU 算法搬到 GPU 上，或者在原型阶段先跑通再逐段替换成手写 kernel。

示例里同一件事用 Thrust 写一遍：

.. literalinclude:: ../examples/23_cub_and_thrust.cu
   :language: cuda
   :start-at: // 4. Thrust
   :end-before: CUDA_CHECK(cudaFree(d_in));

一个有意思的对照：同样对 16M 个 int 排序，``thrust::sort`` 3.712 ms，``cub::DeviceRadixSort::SortPairs`` 4.981 ms。Thrust 更快不是因为它实现更好——Thrust 的设备端 ``sort`` 底层调用的正是 CUB 的 radix sort。差别在数据类型：``SortPairs`` 要同时搬运 keys 和 values 两份数据（示例里 values 就是那份 16M 的数组），访存翻倍；``sort`` 只排序一份。**用 CUB 时选对接口比换库更重要**。

Thrust 的几个实用点：

+ ``device_vector`` 的构造函数 **会同步执行 H2D 拷贝**。``thrust::device_vector<int> d(h.begin(), h.end())`` 看着人畜无害，实际是一次阻塞拷贝；放在热循环里就成了性能杀手
+ 算法的执行位置由迭代器决定。``device_vector`` 的迭代器 → 设备端执行；``host_vector`` 的迭代器 → 主机端执行；混用时 Thrust 会自动插入拷贝，性能全丢
+ 需要显式指定执行位置时传执行策略：``thrust::sort(thrust::device, ...)`` ，也可以传自己的 stream：``thrust::sort(thrust::cuda::par.on(stream), ...)`` 。不传 stream 时算法跑在默认流上，会和你的多流设计冲突
+ ``thrust::transform`` + 自定义仿函数（functor）能替代大量"逐元素"kernel，但每个算法都是一次独立 launch，短算法串起来时开销可观——这种情况用 ``thrust::transform`` 的组合或 ``cub::DeviceTransform`` 一次做完

.. warning::

   Thrust 的方便是有代价的：一次 ``thrust::reduce`` 内部可能做多次 kernel launch 和临时分配，时间线上看是几段不连续的 kernel。要在生产代码里用，先用 ``nsys`` 看清它到底发了什么，再决定留在 Thrust 还是换成 CUB 的 device-wide 接口（后者临时内存由你控制）。

CUTLASS：需要定制 GEMM 时的起点
--------------------------------

cuBLAS 是"调一个函数"，CUB 是"调一个算法"，CUTLASS 是"用模板拼一个 kernel"。它是 NVIDIA 开源的 header-only 模板库，把 GEMM（以及卷积、Attention 等）拆成可组合的部件：global 到 shared 的搬运策略、warp 级 ``mma`` 的形状、主循环的流水级数、epilogue 干什么。产物的性能与 cuBLAS 同一水平，代价是你得选对那一长串模板参数。

.. note::

   CUTLASS 不是 CUDA Toolkit 的组成部分，需要单独 clone 仓库并把 ``include/`` 加进头文件搜索路径（``-I/path/to/cutlass/include`` ）。因此本项目的 ``examples/`` 里没有 CUTLASS 示例——它无法保证在任何装了 ``nvcc`` 的机器上编译。下面两段代码是 **示意** ，参数要按实际 shape 和目标架构调整。

最小可用形态（2.x 风格的 ``device::Gemm`` 接口，3.x 中仍保留为 legacy）：

.. code-block:: cuda

    // 示意：FP16 输入、FP32 累加、FP32 输出。示例目录里没有对应文件
    #include <cutlass/gemm/device/gemm.h>

    using Gemm = cutlass::gemm::device::Gemm<
        cutlass::half_t, cutlass::layout::RowMajor,      // A
        cutlass::half_t, cutlass::layout::RowMajor,      // B
        float, cutlass::layout::RowMajor,                // C / D
        float,                                          // 累加类型
        cutlass::arch::OpClassTensorOp,                 // 用 Tensor Core
        cutlass::arch::Sm80,                            // 目标架构
        cutlass::gemm::GemmShape<128, 128, 32>,         // CTA tile
        cutlass::gemm::GemmShape<64, 64, 32>,           // warp tile
        cutlass::gemm::GemmShape<16, 8, 16>,            // mma 指令形状
        cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        3>;                                             // 流水级数

    Gemm gemm_op;
    cutlass::Status status = gemm_op({m, n, k}, {d_a, lda}, {d_b, ldb},
                                     {d_c, ldc}, {d_c, ldc}, {alpha, beta});

这一串模板参数就是 CUTLASS 的主要门槛，每个都对应一个设计决策：CTA tile 越大，寄存器压力和占用率的矛盾越尖锐；stage 数决定 ``cp.async`` 的流水深度，显存带宽受限时加 stage 有效；``OpClassTensorOp`` + ``Sm80`` 选定走哪一代 MMA 指令；epilogue 换成自定义 functor 就能把 bias、激活、反量化融进去——这正是 cuBLAS 不提供而 CUTLASS 提供的能力。

3.x 起后端换成了 CuTe，接口变成"先用 ``CollectiveBuilder`` 拼出 kernel 类型，再套 ``GemmUniversalAdapter`` 执行"：

.. code-block:: cuda

    // 示意：Hopper 上的 FP16 GEMM，示例目录里没有对应文件
    using GemmKernel = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        cutlass::half_t, cutlass::layout::RowMajor, 8,
        cutlass::half_t, cutlass::layout::RowMajor, 8,
        float,
        cutlass::gemm::GemmShape<128, 128, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>,
        cutlass::gemm::GemmShape<16, 8, 16>,
        cutlass::epilogue::TmaWarpSpecialized>::CollectiveKernel;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

好处是底层换成了 CuTe 的 layout / tiled copy 抽象，kernel 能跟着新一代硬件（TMA、thread block cluster）自动升级；代价是资料分成两套，网上搜到的示例大多还是 2.x 的 legacy 写法，照抄时要先确认版本。

工程上要提前知道几件事：

+ **只实例化用到的配置**。CUTLASS 是模板库，每套 shape 与类型组合都会编出一份完整 kernel，全开会让编译时间到分钟级、二进制膨胀到几十 MB。实践中按输入规模准备两三套配置，运行时按 shape 分发
+ **参数检查别省**。``gemm_op.can_implement(args)`` 会告诉你这套配置能否处理当前 shape（对齐和 leading dimension 都要满足），失败时它直接返回错误，而不是算出一个错的结果
+ **workspace 要自己给**。split-K、stream-K 这类并行策略需要额外显存，先用 ``gemm_op.get_workspace_size(args)`` 查大小再分配
+ **先抄再调**。仓库自带 ``cutlass_profiler`` ，给定 shape 和数据类型后会枚举所有可用配置并实测性能，照着最快的那个抄参数，比读文档逐个试快得多

什么时候值得上 CUTLASS：标准 GEMM 用 cuBLAS 就好；需要 **自定义 epilogue** （GEMM + bias + 激活 + 反量化）、特殊布局（分组 GEMM、MoE 的变长 expert）、或者要研究、复现某个 kernel 技巧时，CUTLASS 是现实选择——它让你不必从 ``__shared__`` 和 ``mma.sync`` 写起。

.. tip::

   CUTLASS 同时是一份好教材：仓库 ``examples/`` 目录下的例子按难度递增（从 ``00_basic_gemm`` 起步），一路教到 TMA 与 warp specialization。读完再回头看 :doc:`advanced` 的 Tensor Core 一节，会明白 cuBLAS 那 7.26 TFLOPS 是怎么攒出来的。

.. admonition:: 把 GEMM 拆成模板的那批人
   :class: aside

   CUTLASS 在 2017 年前后开源，主导者是 NVIDIA 的 Andrew Kerr 等人。它要解决的是一个很具体的问题：cuBLAS 只给一个函数，性能好但形状固定；而深度学习里的 GEMM 后面总想跟一点自己的东西（bias、激活、量化）。CUTLASS 的做法是把一个 GEMM kernel 拆成可组合的模板组件——global 到 shared 的搬运策略、warp 级 ``mma`` 的形状、流水级数、epilogue——让使用者拼出自己的那一份，同时把性能维持在 cuBLAS 的量级。

   这个"拆开"的思路后来波及了整个生态：FlashAttention 这类算子库借用的仍是同一套分块与流水骨架；3.x 换成 CuTe 之后，连布局与拷贝也被抽象成可复用的描述。可以说今天讨论"手写 GEMM"时，实际讨论的往往是"在 CUTLASS 的组件里怎么选"。

   回到本章的判断顺序：先看 cuBLAS 能不能覆盖，需要融合再上 CUTLASS，最后才是从 ``__shared__`` 写起——这条路线的可行性，很大程度上是这批人把门槛挪低换来的。

其他库
----------

前面四个库覆盖的是"标准形状"里最常见的那几类：稠密 GEMM、归约与排序、逐元素算法。剩下的库各守一个更专门的领域，它们的共同点是——**替你踩掉的那个坑都非常具体，而且第一次自己写时基本发现不了** ：

+ 手写 FFT 要在精度和速度之间自己选旋转因子的递推方式，误差随长度累积，还得处理非 2 的幂的长度与非单位步长的布局
+ 手写随机数要自己保证"同一 seed 可复现"与"周期足够长"，同余参数选错会让采样出现可测的相关性，而这种错误在结果里看不出来
+ 手写稀疏算子的性能完全由存储格式决定，同一份数据换个格式就能差几倍
+ 手写图算法要自己处理不规则前沿（frontier）的负载不均，BFS 相邻两层的宽度常常差两个数量级

所以下面按"什么时候用它"分组，每类只给一句定位加一个典型场景，接口细节查 :doc:`appendix` 的常用库速查。

**FFT** 用 cuFFT。定位是"批量、多维、实数与复数混合的傅里叶变换"，典型场景是频域卷积、谱分析、雷达与声学的脉冲压缩。它内部替你决定的是长度分解（混合 radix，质数长度走 Bluestein）、批量维度怎么切、workspace 要多大。这些决定都固化在 ``cufftPlan`` 里——**plan 描述的是形状与布局，不是数据** ，因此要在热循环外建一次、反复用。

**随机数** 用 cuRAND。定位是"设备上直接出随机数，不必先在主机算好再拷过去"，典型场景是 dropout 掩码、权重初始化、蒙特卡洛采样。它替你决定的是生成器（Philox / XORWOW / MRG）和每条线程的状态怎么保存；状态对象 ``curandState`` 要按线程持有，大小直接吃寄存器或显存，这是它唯一需要你操心的设计点。另有一个坑：同一 seed 在主机端与设备端给出的序列不同，跨端比对结果前先确认这一点。

**稀疏** 用 cuSPARSE。定位是"矩阵里大部分是零"的乘法与求解，典型场景是 GNN 的邻接传播、结构力学的刚度矩阵、稀疏注意力。它替你选择格式对应的 kernel，但 **格式本身由使用者决定** ，而格式选错就是几倍的差距——这一条展开在 :doc:`appendix` 的 cuSparse 一节。稠密侧的分解（LU、QR、SVD、特征值）走 cuSOLVER，它同时提供稠密与稀疏两套接口，两套的 handle 与描述符不能混用。

**图算法** 用 cuGraph。定位是把 BFS、PageRank、连通分量、三角计数这类整图算法当成一次调用，典型场景是推荐系统的多跳邻居扩展与风控的团伙发现。它的隐含前提是整图常驻显存，图规模超过显存时它帮不上忙；另外它属于 RAPIDS 而不在 CUDA Toolkit 里，装法与其它非 Toolkit 依赖一起管。

**通信** 用 NCCL。定位是"多卡之间的集合通信"，典型场景是数据并行的梯度 AllReduce。这已经不属于单卡问题，展开在 :doc:`multi_gpu` 。

什么时候直接用、什么时候绕开：

#. 输入输出是规则张量（矩阵、张量、序列）、中间结果不需要落地——直接用库
#. 同一形状会被反复调用（迭代求解器、每一层前向）——直接用库；只调一次的陌生形状，先算一遍固定开销
#. 库不在 CUDA Toolkit 里时（cuGraph、NCCL）多算一笔部署成本：它省下的开发时间值不值多一个依赖
#. 精度与可复现要求能提前定出验收线——定不出来就先别上库（FFT 的长度分解、随机数的生成器、稀疏的求和顺序都会影响末几位）
#. 需要在主机端与设备端比对同一份随机序列、或要求跨架构逐位一致——随机数与 FFT 的默认行为都不保证，先查文档再决定

反例一：**规模不够** 。一千个点的一维 FFT、32×32 的矩阵乘、一千个元素的排序，完整走一遍"建 plan → 转布局 → 执行 → 销毁"往往比一个朴素 kernel 还慢。库的收益来自"同一形状长时间重复"，不是"跑一次任意形状"。

反例二：**稀疏度不够** 。一个九成元素都非零的矩阵用 CSR 做 SpMV，会比直接当稠密矩阵调 ``cublasSgemv`` 慢：稀疏 kernel 省下的是访存字节，付出的是不规则访存与逐行索引开销。先算非零率再决定，经验分界大致落在百分之一到百分之十之间，中间地带只能实测。

两类反例的教训相同：判据是"这个形状下实测哪个快"，而不是"它是不是 FFT / 是不是稀疏"。

什么时候还是自己写
----------------------

本章前面几节都在说"该用库"，这一节给反面的边界。原因不是库写得不好，而是 **库为了覆盖所有形状，必须做一些你自己写时可以不做的事** ，这些操作的代价是结构性的：

+ **形状通用化** ：非对齐的维度要 padding、任意 stride 要支持、batch 可大可小。代价是 kernel 里始终带着这些分支与额外的地址计算
+ **布局归一** ：cuBLAS 要列主序，cuDNN 要 NHWC 才走 Tensor Core，cuSPARSE 要先转成它认识的格式。每次转换都是一次完整的读写，花的是你的显存带宽
+ **阶段固定** ：库的 GEMM 只有那几种 epilogue，中间结果必须落回显存。两个算子连做就要读写两遍，而融合写法只读一遍、写一遍
+ **固定开销** ：handle、plan、descriptor、workspace 都是"按形状建一次"的对象。每轮重建的话，几微秒的 kernel 会被几十微秒的初始化淹没

示例里这几样都刻意放在热循环之外——handle 只建一次，``gemm`` 只捕获它：

.. literalinclude:: ../examples/22_cublas_gemm.cu
   :language: cuda
   :start-at: cublasHandle_t handle = nullptr;
   :end-before: const float alpha = 1.0f;

把它挪进循环，测出来的就不再是 GEMM 的时间。下面五条判据，任意一条成立就值得自己写：

#. **库的 kernel 在 profiler 里占比不高** ：先看这个算子占端到端多少，再决定动不动手。占比不到一成时，换库、换算法都改不了总时间
#. **形状不落在库的甜点区** ：维度不是 16 或 8 的倍数、batch 为 1、单边小于 64 的 GEMM、行宽只有几十的归约。库会为通用性付出 padding 与布局转换，而这些是纯开销
#. **中间结果不该落地** ：两三个算子连做，且中间张量比输入还大（例如 attention 里那个 n² 的 score 矩阵）。库只给固定组合，省不下这一趟显存往返
#. **布局是你自己的** ：分块稀疏、图结构、变长序列、自定义结构体。库的接口表达不了，硬塞进去要先转格式，而转格式的成本常常超过计算本身
#. **单次工作太小** ：一次调用只处理几千个元素，或者整个算子只有几微秒。库的句柄准备、workspace 分配、多段 kernel launch 会把这些收益全吃掉（launch 开销见 :doc:`performance` ）

这几条判据的共同前提是 **先量再写** ：用 profiler 记下该算子占端到端的时间、实际带宽和占用率，替换后用同一套指标比。没有基线的手写优化，往往只是把库的通用分支换成了自己没意识到的低效写法。

手写的正确形态是 **只针对一种形状** ：把维度、步长、批大小写成编译期常量，把对齐与 ``__restrict__`` 当作强假设，这样才拿得掉库必须保留的分支。写一个"什么形状都能处理"的手写 kernel，等于用更高的成本重造一遍库。

反例有两个，都是"用了库反而更慢"：

+ **小矩阵** 。32×32 的 GEMM 调 ``cublasSgemm`` ，主机侧的准备与提交开销就是几十微秒；一个 1024 线程的朴素 kernel 只要几微秒。规模没到能摊薄固定开销的量级时，库在这里是负收益。批量小矩阵要用 ``cublasSgemmStridedBatched`` 一次发射，而不是循环调单次接口
+ **小数据量** 。给一千个 float 排序而去调 ``cub::DeviceRadixSort`` ，要先问 workspace（两次临时参数调用）、再分配、再发射多段 kernel，端到端比主机侧的 ``std::sort`` 还慢——数据还在显存里，来回拷贝的时间都没算进去

判断顺序建议是：先确认库能不能覆盖（能就别自己写）→ 需要融合或自定义布局时用 CUTLASS 拼，或者用 CUB 的 block 级原语搭 → 最后才从零手写。跳过前两步直接手写，通常是在重复造一个更慢的轮子；但在决定走第三步之前，先用上面五条判据量一遍，比凭感觉可靠。

这些原则落到一个具体算子上是什么样，见下一章 :doc:`capstone` ：从朴素实现到接近带宽上限，每一步都在回答"现在卡在哪、该动哪里"。

.. seealso::

   + cuBLAS、cuDNN、cuSPARSE、Thrust 的接口速查见 :doc:`appendix`
   + Tensor Core 的精度谱系与 WMMA 用法见 :doc:`advanced`
   + 手写的归约、直方图、warp 原语见 :doc:`patterns` 与 :doc:`memory_model`
   + 官方库总览：`NVIDIA CUDA-X Libraries <https://developer.nvidia.com/gpu-accelerated-libraries>`_
   + `CCCL <https://github.com/NVIDIA/cccl>`_ ：CUB、Thrust、libcu++ 的源码与文档
   + `CUTLASS <https://github.com/NVIDIA/cutlass>`_ ：源码、示例与 `文档 <https://docs.nvidia.com/cutlass/>`_
