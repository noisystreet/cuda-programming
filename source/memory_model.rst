内存模型与同步原语
======================

前面的章节讲的都是"怎么把活分出去"，本章讲"分出去之后，怎么保证结果对"。CUDA 的执行模型是弱内存模型（weak memory model）：线程按程序顺序发出访存，但不同线程、不同 SM 观察到的顺序可能不同。不显式处理这一点，程序会以极低的概率给出错误结果，比直接崩溃更难查。

原子性、可见性、顺序
------------------------

讨论并发时经常把三件事混在一起，实际要分开看：

+ **原子性**：一次读-改-写不可被打断。``atomicAdd`` 等原子函数解决的是这个。
+ **可见性**：一个线程的写什么时候能被其他线程读到。
+ **顺序**：多个写之间，其他线程是否保证按同样的先后看到。

CUDA 的原子操作默认只保证原子性。下面这段代码是典型错误直觉——它假设"写数据"一定先于"写 flag"对其他 block 生效：

.. code-block:: cuda

    // 错误：没有任何机制保证 data 的写在 flag 的写之前可见
    data[blockIdx.x] = result;
    flag[blockIdx.x] = 1;

在单线程视角看来两条语句有先后，但写操作要经过每个 SM 私有的 L1、共享的 L2 才落到显存，硬件和编译器都可以重排。读侧同样有问题：如果 flag 是普通变量，编译器可能把它读进寄存器后不再重新读取，循环直接变成死循环。

导致"看不到别人写的东西"的原因有三个：

+ 编译器把变量缓存在寄存器或提升到循环外
+ 写操作还在写缓冲里没到 L2
+ 读操作命中了 L1 中的旧副本（L1 是每 SM 私有、不参与全局一致性，Volta 之后全局写不再缓存在 L1，但读仍可能命中旧行）

线程栅栏（fence）
--------------------

CUDA 提供三个粒度的栅栏：

.. list-table::
   :header-rows: 1

   * - 函数
     - 作用域
     - 典型场景
   * - ``__threadfence_block()``
     - block
     - block 内跨 warp 传递数据，且不想用 ``__syncthreads()``
   * - ``__threadfence()``
     - device
     - 跨 block 传递数据、last-block 收尾、自旋等待
   * - ``__threadfence_system()``
     - system
     - 与主机线程或其他 GPU 共享 mapped 内存时

语义是：**发起线程** 在 fence 之前的所有访存，都先于 fence 之后的访存在对应作用域内可见。它约束的是"顺序"，不保证"已经完成"，也 **不会等待其他线程**——它和 ``__syncthreads()`` 这种 barrier 完全不是一回事。

.. warning::

   把 ``__threadfence()`` 当同步用是最常见的误解。它不会让 CPU 或别的 block 停下来等你，只是给本线程的访存排了个序。需要等待时，要么用 ``__syncthreads()`` （block 内），要么显式自旋等一个标志（跨 block）。

``__syncthreads()`` 到底保证了什么
--------------------------------------

``__syncthreads()`` 同时做两件事：

+ block 内所有线程必须到达这里才能继续（barrier）
+ 它在 block 作用域内起到内存栅栏的作用，因此 shared memory 的写对 block 内其他线程可见

它 **不保证** 跨 block 的任何事情。另一个常见死锁是把它放进分歧分支：

.. code-block:: cuda

    // 错误：部分线程永远到不了 __syncthreads()，整个 block 挂死
    if (threadIdx.x < 32) {
        __syncthreads();
    }

只有 block 内 **所有** 线程都会执行的代码路径上才能放 ``__syncthreads()``。同理，``__syncwarp(mask)`` 是 warp 粒度的 barrier，需要传入实际参与的 lane。

原子操作不等于同步
----------------------

``atomicAdd`` 保证"读-改-写"不可分割，但 CUDA 的原子操作默认是 relaxed 语义：不建立 happens-before 关系。也就是说，"我用原子写了 flag，别人就能看到我之前写的普通数据"这个推论不成立。要建立顺序，必须显式加 fence，或使用带内存序的原子操作：

.. code-block:: cuda

    #include <cuda/atomic>

    __device__ float g_value;
    __device__ cuda::atomic<int, cuda::thread_scope_device> g_flag{0};

    // 写侧：先写数据，再以 release 语义置位
    g_value = 42.0f;
    g_flag.store(1, cuda::memory_order_release);

    // 读侧：以 acquire 语义读 flag，再读数据
    if (g_flag.load(cuda::memory_order_acquire) == 1) {
        use(g_value);   // 这里读到的一定是 42.0f
    }

``cuda::atomic`` 与 ``cuda::atomic_ref`` 属于随 Toolkit 一起发布的 libcu++（头文件 ``<cuda/atomic>`` ，需要 C++17，即 ``nvcc -std=c++17`` ）。``atomic_ref`` 可以对普通指针做原子访问，适合接管已有数据结构：

.. code-block:: cuda

    float v = 0.0f;
    cuda::atomic_ref<float, cuda::thread_scope_device> ref(v);
    ref.fetch_add(1.0f, cuda::memory_order_relaxed);

常见内存序的用途：

+ ``relaxed`` ：只要求原子性，不要求顺序，直方图统计、计数器够用
+ ``acquire`` / ``release`` ：最常用的一对，用于"消费者读 flag、生产者写 flag"
+ ``seq_cst`` ：默认最强，代价也最高，只有在确实需要全局单一顺序时才用

.. admonition:: 旁注 · 内存序是借来的
   :class: aside

   C++11（2011 年）第一次把内存模型写进语言标准：``std::atomic`` 与 ``memory_order_acquire`` 这些概念从此有了精确定义。GPU 这边晚了将近十年——在此之前，CUDA 能给程序员的东西只有默认 relaxed 的原子函数和三档 ``__threadfence()`` ，要表达"先写数据、再置标志"，只能手工插 fence，然后在注释里写清楚自己在保证什么。

   把这些概念搬上 GPU 的是 libcu++：它从 CUDA 11（2020 年）起随 Toolkit 一起发布，头文件是 ``<cuda/atomic>`` ，接口刻意与 ``std::atomic`` 保持一致，只多了一层线程作用域（block、device、system）来对应 GPU 的层级。写过 C++ 并发的人几乎不用重新学。

   代价是作用域必须写对。``thread_scope_device`` 的 release 只对同一块 GPU 上的线程有效，主机线程不会因此看到顺序，反过来也一样。这正是本章开头强调"可见性"与"顺序"要分开看的原因。

跨 block 同步的两个实用模式
------------------------------

.. note::

   两个模式都超出了"线程块之间天然独立"的假设，属于必须自己保证正确性的高级用法。能用两次 launch 解决时，优先用两次 launch——它更简单，也更容易被 profiler 解释。

last-block 收尾（示例 14）
````````````````````````````````````````````````

归约需要把每个 block 的部分和再汇总一次。常见做法是起第二个 kernel（见 :doc:`patterns` 的归约一节），多一次 launch 和一次全局同步。更紧凑的做法是让"最后一个写完的 block"顺手把收尾做掉：

.. code-block:: cuda

    __device__ unsigned int g_retired = 0;   // 已完成的 block 数

    __global__ void reduce_single(const float* in, float* partial, float* out,
                                  int n) {
        __shared__ bool am_last;
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        float v = (idx < n) ? in[idx] : 0.0f;
        v = block_reduce_sum(v);             // block 内归约，thread 0 拿到结果

        if (threadIdx.x == 0) {
            partial[blockIdx.x] = v;
            __threadfence();                 // 关键：先让部分和可见
            unsigned int ticket = atomicInc(&g_retired, gridDim.x - 1);
            am_last = (ticket == gridDim.x - 1);
        }
        __syncthreads();                     // 把 am_last 广播给整个 block

        if (am_last) {                       // 只有最后一个 block 进来
            float sum = 0.0f;
            for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x) {
                sum += partial[i];
            }
            sum = block_reduce_sum(sum);
            if (threadIdx.x == 0) {
                out[0] = sum;
            }
        }
    }

三个细节值得注意：

+ ``__threadfence()`` 不能省。省掉之后，最后一个 block 可能在别的 block 的部分和还没落到 L2 时就开始读，读到的是旧值——这类错误在小数据量下常常"碰巧正确"
+ ``atomicInc(&g_retired, gridDim.x - 1)`` 在计数到上限后回绕到 0，所以每次 launch 结束计数器自动归零，不需要主机侧重置
+ ``am_last`` 是 shared 变量，必须配合 ``__syncthreads()`` 广播；直接让其他线程判断局部变量是错的

代价是每个 block 都要做一次 ``__threadfence()`` 和一次同地址的 ``atomicInc``，最后一个 block 还要串行处理所有部分和。收益是少一次 launch——在 RTX 4060 Laptop 上实测，16M 元素时 kernel 本身有 0.27 ms，省下的几微秒被完全掩盖（1.00x）；1M 元素时 kernel 只有几微秒，才能看出约 1.15x。这也解释了为什么 grid 要固定在同时驻留的 block 数（示例是 144 个）：如果每个元素都给一个 block（16M 元素就是 65536 个），fence 和同地址原子的开销会让单段式反而慢 25% 左右。

自旋等待握手
````````````````````````````````````````````````

producer/consumer 模式可以这样写：

.. code-block:: cuda

    __device__ volatile int g_ready = 0;
    __device__ float g_payload;

    __global__ void handshake(float* out) {
        if (blockIdx.x == 0) {                       // producer
            if (threadIdx.x == 0) {
                g_payload = 42.0f;
                __threadfence();                     // 数据先于标志可见
                g_ready = 1;
            }
        } else {                                     // consumer
            if (threadIdx.x == 0) {
                while (g_ready == 0) {               // volatile 防止读被优化掉
                }
            }
            __syncthreads();
            out[blockIdx.x] = g_payload;
        }
    }

.. warning::

   这段代码有死锁风险，不能直接照搬。CUDA 不保证 block 的调度顺序：如果消费者 block 先占满了所有驻留位置，producer 永远没机会启动，自旋就变成死循环。安全的前提是 **同时驻留的 block 数严格大于等待方数量**，或者干脆改用下面介绍的 cooperative groups。

``volatile`` 在这里的作用只是阻止编译器把读提升出循环，它 **不产生 fence，也不保证顺序**。正确性靠的是 producer 侧的 ``__threadfence()`` 和消费者侧的指针不可缓存。要做到严格的可见性，应该用 ``cuda::atomic`` 的 acquire/release。

cooperative groups 的 grid 同步
-----------------------------------

如果确实需要"所有 block 都到达某一点后再继续"，正规做法是 cooperative groups 的 grid barrier：

.. code-block:: cuda

    #include <cooperative_groups.h>

    namespace cg = cooperative_groups;

    __global__ void two_phase(float* data, int n) {
        cg::grid_group grid = cg::this_grid();
        // 第一阶段：各 block 独立处理自己那段数据
        grid.sync();      // 全 grid 的 barrier，隐含 device 作用域内存栅栏
        // 第二阶段：可以安全读取其他 block 写好的结果
    }

使用约束：

+ kernel 必须用 ``cudaLaunchCooperativeKernel`` 启动，``<<<>>>`` 不行：

  .. code-block:: cuda

      void* args[] = {&data, &n};
      cudaLaunchCooperativeKernel((void*)two_phase, grid, block, args, 0,
                                  nullptr);

+ 设备必须支持 ``cudaDevAttrCooperativeLaunch``
+ **grid 尺寸不能超过同时驻留的 block 数**，否则 ``grid.sync()`` 直接死锁。用 ``cudaOccupancyMaxActiveBlocksPerMultiprocessor`` 乘 SM 数算上限，这也是为什么 cooperative kernel 通常配合 grid-stride loop 使用（见 :doc:`basics`）

在 sm_90 及以后的架构上还有更细的粒度：block cluster（``__cluster_dims__`` 或 launch 时的 cluster 属性），cluster 内的 block 可以访问彼此的 shared memory（distributed shared memory），并用 ``cg::cluster_group::sync()`` 同步。它介于 block 和 grid 之间，是 Hopper 上做跨 block 协作的首选。

warp 级原语
---------------

warp 内的 32 个 lane 共享一个指令流，因此可以低成本地交换数据，不需要经过 shared memory。常用原语：

.. list-table::
   :header-rows: 1

   * - 原语
     - 作用
     - 备注
   * - ``__syncwarp(mask)``
     - 同步 mask 内的 lane
     - Volta 之后必须显式使用
   * - ``__shfl_sync(mask, v, src)``
     - 从 lane ``src`` 取值
     - 广播
   * - ``__shfl_up_sync`` / ``__shfl_down_sync``
     - 取 ``lane ± delta`` 的值
     - 归约、扫描
   * - ``__shfl_xor_sync``
     - 蝶形交换
     - 全归约，步长 16/8/4/2/1
   * - ``__ballot_sync(mask, pred)``
     - 32 位掩码，记录哪些 lane 满足条件
     - 配合 ``__popc`` 计数
   * - ``__any_sync`` / ``__all_sync``
     - 掩码内是否存在 / 全部满足条件
     - 早退判断
   * - ``__match_any_sync(mask, v)``
     - 返回与当前 lane 值相同的 lane 掩码
     - sm_70 及以上
   * - ``__activemask()``
     - 当前活跃 lane 的掩码
     - 只用于诊断，不要拿来做同步
   * - ``__popc`` / ``__ffs`` / ``__clz``
     - 位运算辅助函数
     - 掩码计数、找 leader

**mask 的规则**：Volta 引入独立线程调度后，warp 内的线程可能走到不同位置，所以必须传入"实际参与本次调用"的 lane 集合。写死 ``0xffffffffu`` 而部分 lane 已经提前返回，属于未定义行为。

一个把四种原语用在一起的实用例子：warp 聚合的直方图。每个线程直接对全局直方图做原子加时，同一 warp 命中的 bin 会互相排队；先用 ``__match_any_sync`` 把命中同一个 bin 的 lane 分到一组，只让 leader 提交一次总和，就能把最多 32 次原子加压成 1 次（完整代码见 ``examples/15_warp_primitives.cu`` ）：

.. code-block:: cuda

    // 循环条件是 block 内统一的，所有 lane 都会参与下面的原语
    for (int base = blockIdx.x * blockDim.x; base < n; base += stride) {
        int i = base + threadIdx.x;
        bool valid = i < n;
        unsigned int mask = __ballot_sync(0xffffffffu, valid);
        int bin = valid ? (in[i] & (kBins - 1)) : -1;

        unsigned int peers = 0;
        if (valid) {
            peers = __match_any_sync(mask, bin);
        }
        int leader = __ffs(peers) - 1;        // __ffs 返回 1-based
        if ((threadIdx.x & 31) == leader) {
            atomicAdd(&hist[bin], __popc(peers));
        }
    }

收益完全取决于冲突是否真的存在：bin 数少、冲突集中时提升明显（示例在 8 个 bin、16M 元素上实测约 3.75 倍）；bin 多到每个 warp 很少命中同一个 bin 时，多出来的三条原语反而会把收益抵消掉。

``__shfl_up_sync`` 则可以直接在寄存器里做 warp 内前缀和，不需要 shared memory：

.. code-block:: cuda

    int v = in[i];
    for (int offset = 1; offset < 32; offset <<= 1) {
        int nv = __shfl_up_sync(0xffffffffu, v, offset);
        if ((threadIdx.x & 31) >= offset) {
            v += nv;
        }
    }
    out[i] = v;      // 每个 lane 得到本 warp 内到自己的累计值

.. admonition:: 旁注 · lockstep 时代的终结
   :class: aside

   Volta 之前，同一个 warp 的 32 个 lane 共用一套程序计数器和调用栈，硬件按 lockstep 推进：只要没有分歧，第 n 条指令一定是 32 个 lane 一起执行。不少老代码直接吃这个假设——不写同步，靠"我们本来就在同一拍上"在寄存器之间传值，这种写法叫 warp-synchronous programming。

   ``__shfl`` 系列就是 Kepler（2012 年）为此加进来的：把 lane 之间的数据交换做成一条指令，既不必绕 shared memory，也不用操心 bank conflict。今天教科书里的归约和前缀和模板基本从那时定型。

   Volta（2017 年，V100）引入独立线程调度，每个 lane 有了自己的程序计数器，lockstep 假设正式失效。CUDA 9 因此给所有 warp 原语补上 ``_sync`` 后缀并强制传 mask：不是为了啰嗦，而是让"哪些 lane 参与这次交换"重新变成代码里写明的契约。本节那条 mask 规则，就是这次架构变化留下的遗产。

常见反模式
--------------

.. list-table::
   :header-rows: 1

   * - 写法
     - 问题
     - 正确做法
   * - 用 ``volatile`` 当同步手段
     - 只阻止编译器缓存，不产生 fence，不保证跨 SM 顺序
     - 加 ``__threadfence()`` ，或用 ``cuda::atomic`` 的 acquire/release
   * - 用 ``__threadfence()`` 当 barrier
     - 它不等待任何线程，只给本线程访存排序
     - block 内用 ``__syncthreads()`` ，跨 block 用 cooperative groups
   * - 假设 block 执行顺序
     - 硬件只保证 block 间独立，调度顺序不确定
     - 用 last-block 模式或 grid sync，不要依赖 ``blockIdx`` 的先后
   * - 把 ``__syncthreads()`` 放进分歧分支
     - 部分线程到不了，block 挂死
     - 保证所有线程都执行同一处同步
   * - warp 原语 mask 写死 ``0xffffffff``
     - 部分 lane 已退出时未定义
     - 用 ``__ballot_sync`` 算出实际 mask，或用 ``__activemask()``
   * - 自旋等待没有 ``volatile`` 或原子读
     - 编译器把读提到循环外，变成死循环
     - 用 ``volatile`` 或 ``cuda::atomic`` 读

本章的配套示例：

+ ``examples/14_memory_fence.cu`` ：last-block 收尾，对比单次 launch 与两段式归约，含 ``__threadfence()`` 的作用
+ ``examples/15_warp_primitives.cu`` ：``ballot`` / ``match_any`` / ``popc`` / ``ffs`` 实现 warp 聚合原子加，以及 ``shfl_up`` 前缀和的结果校验

参考：

+ `CUDA C++ Programming Guide: Memory Fence Functions <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-fence-functions>`_
+ `CUDA C++ Programming Guide: Atomic Functions <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomic-functions>`_
+ `libcu++: cuda::atomic <https://nvidia.github.io/libcudacxx/extended_api/synchronization_primitives/atomic.html>`_
+ `CUDA C++ Programming Guide: Cooperative Groups <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups>`_
+ `CUDA C++ Programming Guide: Warp Shuffle Functions <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-shuffle-functions>`_
+ `Using CUDA Warp-Level Primitives <https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/>`_
