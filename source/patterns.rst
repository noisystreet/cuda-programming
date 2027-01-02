并行模式实战
================

上一章的三个示例都是"一个线程算一个元素"的形状：读、算、写，线程之间不交换任何数据。真实算子很少这么简单——数据要复用、结果要合并、多个线程会写到同一个地址，每多一条这样的需求，就多出一个必须自己解决的问题。本章收的五个模式正是按这个顺序排的，由易到难：

+ 逐元素并行（矩阵乘的朴素版）：每个线程独立算一个输出元素，写起来最省心，代价是同一个 A 元素被 N 个线程各读一遍
+ 分块复用（shared memory）：新增 **数据复用** 这个问题。block 协作把 tile 搬上片，A/B 的每个元素只从全局读一次，但怎么摆平片上布局要自己想
+ 跨线程合并（归约）：新增 **块内同步** 这个问题。部分结果要在 block 内逐级合并，shared 树形、warp shuffle、原子累加三条路的差别就在同步了几次、合并了几轮
+ 无序竞争（原子）：新增 **热点地址** 这个问题。所有线程往同一个地址累加，正确性由硬件保证，性能却完全由这个地址有多热决定
+ 寄存器级交换（warp 原语）：新增 **warp 内的可见性** 这个问题。共享指令流的 32 个 lane 直接换寄存器，比走 shared memory 更省，但 mask 写错就是未定义行为

归约之后紧接的"线程栅栏与跨 block 同步"是归约的延伸：两段式归约要两次 launch，用 ``__threadfence()`` 配 last-block 判定可以压成一次，新增的问题是跨 block 的可见性。

每一节的末尾都会给出本机实测（RTX 4060 Laptop，数据规模写在正文里），并且说明这条优化的边界——什么时候不值得这么写：warp 聚合在 bin 数从 8 涨到 256 后收益归零，单段式归约在 grid 过大时反而比两段式慢 25% 左右。先看清边界，再决定要不要把哪段代码搬进自己的 kernel。

机制层面的细节（内存序、fence 的准确语义、warp 原语的 mask 规则）本章只点到为止，展开在 :doc:`memory_model` 。

矩阵乘法
------------

朴素实现让每个线程计算输出矩阵的一个元素，但重复从全局内存读取 A 和 B。分块（tiling）实现让一个 block 协作把数据分块加载到 shared memory，再在片上复用，示例见 ``examples/06_matmul_tiled.cu``，分块尺寸 ``TILE`` 取 16：

.. literalinclude:: ../examples/06_matmul_tiled.cu
   :language: cuda
   :start-at: __global__ void matmul_tiled
   :end-before: int main()

注意每次迭代末尾的 ``__syncthreads()`` 不能省略，否则下一轮加载会覆盖其他线程尚未读完的 shared memory 数据。在 RTX 4060 上以 512×512×512 测试，该实现相对朴素实现约有明显加速；想再往上走，要么用 Tensor Core（见 :doc:`advanced` 的 Tensor Core 一节），要么直接用 cuBLAS（见 :doc:`libraries` ）——手写分块在 512³ 上约 1.02 TFLOPS，cuBLAS 是 7.26 TFLOPS。

.. admonition:: GEMM 背后的几十年
   :class: aside

   矩阵乘之所以有 cuBLAS 这种"官方替你写好"的东西，是因为它比 CUDA 早出现了二十多年。BLAS 标准在 1970 年代末定下来，最初只规定向量与矩阵-向量运算，也就是后来的 Level 1 与 Level 2；Level 3 的矩阵-矩阵乘法要到 1980 年代末才补上。分块、打包、内核选择这些手法，都是从那时起的参考实现一代代磨出来的。

   cuBLAS 随 CUDA 一同提供，命名也直接沿用 BLAS（``sgemm`` 、``dgemm`` ），只是把执行搬到了 GPU 上。

   所以上面 1.02 与 7.26 TFLOPS 的差距不必归咎于自己的分块写法：对手是几十年调优的累积。判据也很实际——这类已经标准化的算子，先问有没有现成库，再考虑自己写。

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

.. admonition:: 一份被反复引用的归约教程
   :class: aside

   归约的这几种写法不是从教科书里长出来的，而是 NVIDIA 的 Mark Harris 在 2007 年前后做的一份逐级优化演示：从最朴素的一线程一元素开始，一路推到 warp shuffle 与多级归约，每一版都给出耗时对照。那份材料后来成了 CUDA 教学的通用模板，本节 shared 树形与 warp shuffle 的排序与它基本一致。

   它之所以耐读，是因为每一步的收益都能用硬件原因解释：减少 ``__syncthreads()`` 的次数、把活跃线程集中在前几个 warp、避开 shared memory 的 bank 冲突。

   今天这类工作多半直接交给 CUB，但读一遍推导仍然值得——它示范的是"用硬件模型解释性能数字"这件事本身。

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

+ grid 尺寸要固定在同时驻留的 block 数（示例是 144 个）。如果像朴素写法那样给每个元素一个 block（16M 元素就是 65536 个 block），每个 block 都要做一次 ``__threadfence()`` 和一次 **同地址** 的 ``atomicInc`` ，实际测下来单段式反而比两段式慢 25% 左右
+ 这类错误的特点是小数据量下经常"碰巧正确"，数据量一大才偶发，因此不要靠跑通一次就认为写对了

内存模型、fence 的准确语义以及自旋等待的死锁风险见 :doc:`memory_model`。

原子操作
------------

原子操作保证对同一地址的读-改-写在所有线程之间不可分割。CUDA 提供 ``atomicAdd`` 、``atomicSub`` 、``atomicExch`` 、``atomicMin`` 、``atomicMax`` 、``atomicCAS`` 等，整型和 ``float`` 都支持，返回值是操作前的旧值。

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

.. admonition:: shared memory 原子是后来才有的
   :class: aside

   "先在片上累计，最后再对全局做几百次原子加"这条技巧，依赖一个容易被忽略的硬件前提：shared memory 上也能做原子操作。早期的 GPU 只对全局内存提供原子操作，片上没有对应指令，同一个 block 的线程也只能挤到 L2 上去抢同一个地址。

   Fermi 一代把原子操作带进了 shared memory，这条优化路径才成立。它的逻辑和上面三条思路同源：原子操作的代价取决于同一时刻有多少线程指向同一地址，而把地址搬近一点是最省事的拆法。

   再往后就是下一节的思路——把竞争收缩到 32 个 lane 之内，连 shared memory 都不用经过。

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

CUDA intrinsics
---------------

逐元素算子做到最后，瓶颈会从"怎么访存"转到"一条指令能做几次运算"。intrinsics 就是为后者准备的：``__hadd2`` 把一个 32 位寄存器当成两个 half 用，一条指令做两次加法。对 ``__half2`` 做逐元素加法（下面只是示意片段，示例目录里没有对应文件）：

.. code-block:: cuda

    #include <cuda_fp16.h>

    __global__ void h2add(const __half2* a, const __half2* b, __half2* c, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            c[i] = __hadd2(a[i], b[i]);
        }
    }

**为什么需要它** 。带宽受限的算子靠向量化访存（``float4`` ）就能接近上限，但一旦进入算力受限的区间——半精度推理、归一化、激活、量化的逐元素部分——"一条指令处理两个元素"是不改算法就能拿到的加速。自己实现这件事等于手写 SIMD 的打包与解包，而编译器认识这些 intrinsic，能直接映射成单条指令。

**机制与取舍在哪** 。每个 intrinsic 就是一条 SASS 指令的封装，中间没有任何运行时决策——这一点与 cuBLAS、CUB 相反，那些库内部会挑 kernel，intrinsic 不会。所以取舍不在"调哪个函数"，而在下面三处：

+ **数据格式** ：``__half2`` 要求两个 half 挤在同一个 32 位寄存器里，于是数据本身要成对、地址要 4 字节对齐、元素个数为奇数时要单独处理尾巴。这一项决定了你愿不愿意付出额外的一次转换
+ **精度** ：half 的尾数 10 位、bf16 只有 7 位。``__hadd2`` 做的是 half 精度的加法，长串累加会明显失真；``__fdividef`` 用近似倒数实现除法，误差比普通的 ``/`` 大几个 ulp。精度损失发生在每一次运算里，会随迭代累积
+ **架构与编译开关** ：原生半精度运算要求 sm_53 及以上，bf16 的 intrinsic 要 sm_80；而 ``--use_fast_math`` 会自动把 ``expf`` 、除法换成同类 intrinsic，它是全工程范围的开关，不是某一处的优化

**判据** ，五条按顺序问：

#. **数据是否天然成对** ：布局本身就按 half2 / float4 组织时才用；要靠 padding 或额外转换凑成对，先扣掉转换的代价再判断
#. **是否真的算力受限** ：先量一次。带宽受限时减少指令不改变时间，这一点在 :doc:`capstone` 的 v3→v4 对照里有直接证据（显存规模下 0.97x，只有 L2 常驻才 1.74x）
#. **精度预算够不够** ：能不能接受 half 累加。不能就把累加留给 float，只在存储与传输上用 half——这是半精度推理里最常用的折中
#. **目标架构是否支持** ：sm_53 / sm_70 / sm_80 各有门槛，写之前确认编译目标，否则在老卡上直接编译不过
#. **编译器开关是否已经做了这件事** ：有些"优化"只是 ``--use_fast_math`` 的效果，先试开关再改代码

**反例** 有三类：

+ **带宽受限的逐元素算子** ：例如 ``y = a * x + b`` 。输入是 float，换成 ``__half2`` 要先 ``__floats2half2_rn`` 转换、算完再转回来，指令数不减反增；而这类 kernel 的时间由显存带宽决定，算力从来不是瓶颈，改动是纯负收益
+ **用 half 做累加** ：half 的尾数只有 10 位，整数只能精确表示到 2048，用 ``__hadd2`` 累加 16M 个元素，误差远超任何验收线。这类求和要用 float 累加，或者分块归约后再合并（见本章前面的归约一节）
+ **为用 intrinsic 而改数据格式** ：把 float 张量整体转成 half 存一遍，多出的那次转换在显存里就是两遍流量（读 float、写 half），后面省下的算力根本补不回来

参考：

+ https://ion-thruster.medium.com/an-introduction-to-writing-fp16-code-for-nvidias-gpus-da8ac000c17f
+ https://docs.nvidia.com/cuda/cuda-math-api/index.html

内联 PTX、Tensor Core 与多 GPU
----------------------------------

这几个主题的示例（``18_ptx_intrinsics.cu`` 、``19_tensorcore_tf32.cu`` 、``20_multi_gpu.cu`` ）在这里只做索引，展开讲解放在 :doc:`advanced` 与 :doc:`multi_gpu` ：

+ ``18_ptx_intrinsics.cu`` 用 ``%smid`` / ``%clock64`` 读特殊寄存器，用 inline PTX 手写 ``shfl.sync.down.b32`` 并与内建函数逐位比对，再用 ``cp.async`` 把 global 数据异步搬进 shared。机制与实测见 :doc:`advanced` 的 PTX 与内联汇编一节
+ ``19_tensorcore_tf32.cu`` 在同一份输入上跑 FP32（CUDA core 分块）、TF32（WMMA）、FP16（WMMA）三条路径，以 CPU 双精度结果为基准统计误差：0.264 / 0.073 / 0.051 ms，1.02 / 3.69 / 5.31 TFLOPS，最大相对误差 4.4e-07 / 3.9e-05 / 3.9e-05。精度谱系与"什么时候值得用"见 :doc:`advanced` 的 Tensor Core 一节，生产级替代方案见 :doc:`libraries` 的 cuBLAS 一节
+ ``20_multi_gpu.cu`` 枚举设备、打印 P2P 能力矩阵，在双卡机器上做跨卡拷贝校验与带宽测量（单卡机器自动跳过跨卡部分并照常返回 ``PASS`` ）。拓扑解读、跨卡同步与 NCCL 见 :doc:`multi_gpu`

事件计时、多流流水线、流优先级、CUDA Graph 的示例在 :doc:`async` ；统一内存与内存池的示例在 :doc:`memory_management` ；cuBLAS、CUB、Thrust 的示例在 :doc:`libraries` 。

下一步
----------

本章关心的是"算子怎么组织线程"，对内存空间、同步原语在语义层面到底保证什么只做了最低限度的交代。接口怎么声明、怎么编译，回查 :doc:`api` （``__shared__`` / ``__constant__`` 的写法、动态 shared memory 的启动参数、NVCC 的架构选项都在那里）；语义保证到哪里，要看 :doc:`memory_model` ：``__syncthreads()`` 的确切作用域、``__threadfence()`` 与内存序、自旋等待为什么会死锁。再往后读 :doc:`memory_management` ，讲显存的五种分配方式与统一内存。
