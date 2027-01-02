GPU 结构与执行模型
======================

第一个 kernel
----------------

本章所有示例都在仓库根目录的 ``examples/`` 下，可以直接编译运行：

.. code-block:: bash

    make -C examples        # 编译全部示例，产物在 examples/bin/ 下
    make -C examples run    # 依次运行
    ./examples/bin/01_hello # 查询设备信息并启动第一个 kernel

从 `cuda-samples <https://github.com/NVIDIA/cuda-samples>`_ 可以下载更多官方例子:

.. code-block:: bash

    git clone https://github.com/NVIDIA/cuda-samples.git
    cd cuda-samples
    # 选择与当前CUDA环境一致的 tag（如 v12.6、v13.0）
    version=v12.6
    git checkout $version
    #安装依赖项
    sudo apt install libopenmpi-dev libglut-dev libegl-dev libfreeimage-dev -y
    #编译
    make -j4

编译之后，可以先运行两个demo程序来检查一下CUDA是否可用。
生成的可执行文件在 ``bin/x86_64/linux/release`` 目录下

**查询设备信息** ``deviceQuery``

进入 ``bin/x86_64/linux/release`` 目录，执行 ``deviceQuery`` 程序，运行之后，典型输出如下（以 GTX 1650 为例，仅作参考）：

.. code-block:: bash

    ./deviceQuery Starting...

    CUDA Device Query (Runtime API) version (CUDART static linking)

    Detected 1 CUDA Capable device(s)

    Device 0: "NVIDIA GeForce GTX 1650"
    CUDA Driver Version / Runtime Version          12.1 / 11.8
    CUDA Capability Major/Minor version number:    7.5
    Total amount of global memory:                 3904 MBytes (4093509632 bytes)
    (014) Multiprocessors, (064) CUDA Cores/MP:    896 CUDA Cores
    GPU Max Clock rate:                            1515 MHz (1.51 GHz)
    Memory Clock rate:                             6001 Mhz
    Memory Bus Width:                              128-bit
    L2 Cache Size:                                 1048576 bytes

    ......

    deviceQuery, CUDA Driver = CUDART, CUDA Driver Version = 12.1, CUDA Runtime Version = 11.8, NumDevs = 1
    Result = PASS

可以看出该GPU有14个SM，896个 ``CUDA core`` ，最后的 ``Result=PASS`` 表明运行没有问题。项目自带的 ``examples/01_hello.cu`` 用更紧凑的代码输出了同样的设备信息，运行效果见章节 :doc:`examples`。

**带宽测试** ``bandwidthTest``

进入 ``bin/x86_64/linux/release`` 目录，执行 ``bandwidthTest`` 程序，输出如下：

.. code-block:: bash

    [CUDA Bandwidth Test] - Starting...
    Running on...

    Device 0: NVIDIA GeForce GTX 1650
    Quick Mode

    Host to Device Bandwidth, 1 Device(s)
    PINNED Memory Transfers
        Transfer Size (Bytes)   Bandwidth(GB/s)
        32000000                6.2

    Device to Host Bandwidth, 1 Device(s)
    PINNED Memory Transfers
        Transfer Size (Bytes)   Bandwidth(GB/s)
        32000000                6.5

    Device to Device Bandwidth, 1 Device(s)
    PINNED Memory Transfers
        Transfer Size (Bytes)   Bandwidth(GB/s)
        32000000                169.8

    Result = PASS

可以看到H2D、D2H和D2D的带宽数据。

NVIDIA GPU 硬件结构
------------------------

GPU与CPU相比，具有更强的计算能力，但是GPU只是一种协处理器，需要在CPU的作用下才能完成计算任务。将CPU侧称为host，GPU侧称为device，数据通常是从CPU拷贝到GPU后，在GPU上进行计算，完成后再拷贝回CPU。

两者在设计取向上差别很大：CPU 用少量核心配合大容量缓存和复杂的乱序执行、分支预测来压低单线程延迟；GPU 用大量简单核心配合硬件多线程（warp 切换）来提高吞吐。这决定了 CUDA 编程的基本思路——**让足够多的线程同时做同类计算，并尽量合并访存**。

.. admonition:: 旁注 · "GPU" 这个词的来历
   :class: aside

   1999 年 NVIDIA 发布 GeForce 256，把它称作世界上第一颗 GPU。这个说法有具体的硬件背景：芯片上集成了固定的变换与光照（T&L）单元，把原本由 CPU 承担的三维几何计算接了过来。不过那时的显卡仍然只能通过图形 API 驱动，直到 2001 年 DirectX 8 引入可编程的顶点着色器与像素着色器，程序员才开始真正给这些核心写程序。

   这段历史正好解释了本节的分工：GPU 从出生起就是一台专职的吞吐机器，负责重复而规整的计算；CPU 负责控制流程、分支与不规则的部分。CUDA 没有改变这个分工，只是把图形 API 那层壳摘掉了。

SM 与计算单元
````````````````````````````````````````````````

SM（Streaming Multiprocessor，流多处理器）是 GPU 上独立的调度与执行单元，一个 SM 内部结构大致如下（以 sm_89 为例） [#sm]_：

+ 4 个处理块（processing block），每个处理块有一个独立的 warp 调度器和 32 个 FP32 core
+ 共 128 个 FP32 core，其中 16 个同时支持 INT32 指令，因此整数与浮点运算可以并行发射
+ 4 个第四代 Tensor Core，专门做矩阵乘加，是深度学习算力的主要来源
+ 16 个 SFU（Special Function Unit），负责 ``sin`` 、 ``exp`` 、 ``rsqrt`` 等超越函数
+ 64K 个 32 位寄存器，以及最多 100 KB 的 shared memory / L1 缓存（二者共享同一块片上存储）

本机的 RTX 4060 Laptop 有 24 个 SM，所以 FP32 core 总数是 24 × 128 = 3072，这正是 ``deviceQuery`` 里 CUDA Cores 一栏的数字来源。

需要注意 CUDA core 和 Tensor core 的分工完全不同：前者做标量加减乘除，后者以矩阵分片为单位做乘累加。同一份代码用不用 Tensor Core，算力相差可以到一到两个数量级，因此矩阵类计算要优先考虑走 Tensor Core（见 :doc:`advanced` 中的 WMMA 一节）。

这些参数都可以在运行时查询，不必死记：

.. code-block:: cuda

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::cout << std::format("SM count: {}, threads per SM: {}\n",
                             prop.multiProcessorCount,
                             prop.maxThreadsPerMultiProcessor);
    std::cout << std::format("registers per SM: {}, shared per SM: {}\n",
                             prop.regsPerMultiprocessor,
                             prop.sharedMemPerMultiprocessor);

内存层次
````````````````````````````````````````````````

CUDA 的内存层次决定了程序能跑多快，按距离计算单元的远近分为：

+ Register：线程私有，编译器分配，速度最快，但数量有限（每个线程最多 255 个）
+ Shared memory：block 内所有线程共享，片上存储，由程序员显式管理，是分块算法的关键
+ L1 / Read-only cache：block 内隐含共享，由硬件自动管理，无法显式控制
+ L2 cache：整个 GPU 共享，所有 SM 的访存都会经过它
+ Global memory：显存，容量最大、延迟最高，也是 H2D / D2H 拷贝的对象

访问路径大致是：线程先看寄存器，miss 后依次落到 shared memory（仅限显式访存）、L1、L2，最后才到显存；写操作同样要逐级穿过去，这也是"写完不 fence 别人可能看不到"的物理原因。

.. mermaid:: _static/memory_hierarchy.mmd

下表给出量级参考（不同架构会有出入，具体数值建议用 microbenchmark 实测）：

.. list-table::
   :header-rows: 1

   * - 层次
     - 作用域
     - 生命周期
     - 访问延迟（量级）
   * - Register
     - 线程
     - kernel
     - 1 cycle
   * - Shared memory
     - block
     - block
     - 20 ~ 30 cycles
   * - L1 / Read-only
     - block
     - block
     - 30 cycles
   * - L2
     - 设备
     - 进程
     - 约 200 cycles
   * - Global memory
     - 设备
     - 进程
     - 400 ~ 800 cycles
   * - Host memory（pinned）
     - 主机
     - 进程
     - 微秒级（PCIe / NVLink）

延迟之外还要看带宽：以本机为例，显存带宽约 272 GB/s（128-bit 位宽 × 17 Gbps），而跨 PCIe 的拷贝通常只有 20 ~ 30 GB/s，相差一个数量级。所以能用一次大拷贝解决的事情，不要拆成很多次小拷贝。

.. admonition:: 旁注 · HBM 为什么出现在显存里
   :class: aside

   提升显存带宽只有两条路：把频率推高，或者把总线加宽。GDDR 走前者，代价是功耗；HBM 走后者——显存颗粒与 GPU 封装在同一块基板上，通过硅中介层（interposer）连出极宽的总线。HBM 由 AMD 与 SK 海力士共同推动，2015 年首次用在 AMD 的显卡上；NVIDIA 从 2016 年的 P100 起，在数据中心卡上改用 HBM2。

   这解释了一个常见困惑：同样叫"显存带宽"，消费卡与数据中心卡能差出一个量级，因为位宽是 128 位还是几千位，在封装阶段就定死了，软件层无法弥补。

   所以上面那条建议在两种卡上都成立——搬运次数是程序员能控制的变量，位宽不是。

Compute Capabilities
````````````````````````````````````````````````

介绍 [#compute_capability]_：

`"The compute capability of a device is represented by a version number, also sometimes called its “SM version”. This version number identifies the features supported by the GPU hardware and is used by applications at runtime to determine which hardware features and/or instructions are available on the present GPU."`

`"The compute capability comprises a major revision number X and a minor revision number Y and is denoted by X.Y."`

编译时的 ``-arch=sm_XY`` 与运行时的 ``X.Y`` 指的是同一件事。常见对应关系：

.. list-table::
   :header-rows: 1

   * - Compute Capability
     - 架构
     - 代表产品
   * - 7.5
     - Turing
     - GTX 1650 / RTX 20 系
   * - 8.0
     - Ampere（数据中心）
     - A100
   * - 8.6 / 8.9
     - Ampere（消费级）/ Ada
     - RTX 30 系 / RTX 40 系
   * - 9.0
     - Hopper
     - H100

对于8.x（8 for devices based on the NVIDIA Ampere GPU architecture） [#cc_example]_：

.. code-block:: bash

    A Streaming Multiprocessor (SM) consists of:
    64 FP32 cores for single-precision arithmetic operations in devices of compute capability 8.0 and 128 FP32 cores in devices of compute capability 8.6, 8.7 and 8.9,
    32 FP64 cores for double-precision arithmetic operations in devices of compute capability 8.0 and 2 FP64 cores in devices of compute capability 8.6, 8.7 and 8.9
    64 INT32 cores for integer math,
    4 mixed-precision Third-Generation Tensor Cores supporting half-precision (fp16), __nv_bfloat16, tf32, sub-byte and double precision (fp64) matrix arithmetic for compute capabilities 8.0, 8.6 and 8.7 (see Warp Matrix Functions for details),
    4 mixed-precision Fourth-Generation Tensor Cores supporting fp8, fp16, __nv_bfloat16, tf32, sub-byte and fp64 for compute capability 8.9 (see Warp Matrix Functions for details),
    16 special function units for single-precision floating-point transcendental functions,
    4 warp schedulers.

参考：

.. [#compute_capability] https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capability
.. [#cc_example] https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities
.. [#sm] https://stevengong.co/notes/Streaming-Multiprocessor

+ https://www.myzhar.com/blog/tutorials/tutorial-nvidia-gpu-cuda-compute-capability/
+ `warp深度解析 <https://blog.51cto.com/u_15127500/3641722>`_
+ `Warp Scheduling and Divergence <https://cse.iitkgp.ac.in/~soumya/hp3/slides/warp-divr.pdf>`_
+ `CUDA Refresher <https://developer.nvidia.com/blog/tag/cuda-refresher>`_

SIMT 执行模型
------------------------

CUDA 采用 SIMT（Single Instruction, Multiple Threads）模型：程序员写的是单线程视角的标量代码，硬件把 32 个线程打包成一个 warp，用同一套指令发射单元驱动它们执行同一条指令。

线程组织与索引
````````````````````````````````````````````````

一个 kernel 启动时的线程组织分三层，都可以用 ``dim3`` 定义成一维、二维或三维：

+ grid：一次 launch 启动的所有 block，维度是 ``gridDim`` ，当前 block 的坐标是 ``blockIdx``
+ block：一个 block 内的所有线程，维度是 ``blockDim`` ，当前线程的坐标是 ``threadIdx``
+ thread：最小编程单位

三者的包含关系与硬件映射如图。block 是"打包投递"的单位，硬件把它整体分配给某个 SM，SM 再把 block 内的线程按 32 个一组切成 warp 调度：

.. mermaid:: _static/thread_hierarchy.mmd

对一维数据，全局索引是：

.. code-block:: cuda

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

处理二维数据（如图像、矩阵）时，用二维 grid 和二维 block 更直观，坐标不要写反：

.. code-block:: cuda

    // block(32, 32)，grid((n + 31) / 32, (m + 31) / 32)
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < m && col < n) {
        out[row * n + col] = in[row * n + col];
    }

几个容易踩的约束：

+ ``blockDim.x * blockDim.y * blockDim.z`` 不能超过 1024（``prop.maxThreadsPerBlock``）
+ grid 的每一维上限是 2^31 - 1，block 每一维上限是 1024，实际程序按数据规模反推 grid
+ 线程总数一般不是 block 大小的整数倍，必须做边界检查，否则会越界读写
+ 硬件只保证 block 之间独立、执行顺序不确定，因此不要假设 block A 先于 block B 执行

warp 与指令执行
````````````````````````````````````````````````

warp 是调度的基本单位，大小固定为 32 个线程（``prop.warpSize``）。一个 block 的线程会被按 ``threadIdx.x`` 顺序切成若干个 warp，例如 block = 256 时有 8 个 warp。

理解 warp 有三个直接后果：

+ 同一个 warp 内的 32 个线程执行的是 **同一条指令**，只是操作的数据不同，所以线程级并行不会减少指令条数
+ 内存访问以 warp 为单位合并（coalescing）：32 个线程访问连续地址时只需一次事务，跨得越散事务越多
+ warp 是延迟隐藏的粒度：一个 warp 阻塞在访存上时，调度器切换到其他常驻 warp 继续发射，这就是 GPU 不需要乱序执行也能跑满的原因

从 Volta 开始硬件支持独立线程调度（independent thread scheduling），warp 内的线程可以各自推进到不同位置，但为兼容旧代码，仍然需要 ``__syncwarp()`` 显式同步同一 warp 内的线程。

.. admonition:: 旁注 · warp 这个词借自纺织
   :class: aside

   warp 的原义是织机上的经线：一组被平行拉直、由同一套提花机构统一抬落的线。拿它命名"同一指令流下的一组线程"相当贴切——32 个 lane 像经线一样并排前进，指令像梭子一样横穿而过。

   配套的术语也一起搬了过来：divergence 在纺织里同样有"线走岔"的意象，而分支一旦岔开，这 32 根线只能先走一条、再回来走另一条。

   这个比喻还有个技术上的后续：Volta 支持独立线程调度之后，"32 个 lane 必然在同一位置"不再是硬件保证，于是 NVIDIA 给 warp 原语统一加了 ``__sync`` 后缀，要求显式写出参与的 mask。

warp 分歧（divergence）
````````````````````````````````````````````````

如果一个 warp 内的线程走了不同的分支，硬件无法同时执行两条路径，只能先执行一条、把不满足条件的 lane 屏蔽掉，再执行另一条。此时 warp 的吞吐按分支数摊薄。

``examples/08_warp_divergence.cu`` 把这件事量化了出来：两个 kernel 的有效计算量完全相同，区别只是一个把工作放在按 lane 劈开的分支里，另一个所有 lane 均匀分担。

.. code-block:: cuda

    // 分歧：只有 lane < 16 的线程进入循环，另外 16 个 lane 只能等待
    int lane = threadIdx.x & 31;
    float acc = in[idx];
    if (lane < 16) {
        for (int i = 0; i < 2 * kIters; ++i) {
            acc = acc * 1.0000001f + 1.0f;
        }
    }
    out[idx] = acc;

在 RTX 4060 Laptop 上的实测结果是分歧版本耗时约为无分歧版本的 1.99 倍，与"一半 lane 闲置"的预期一致。

减少分歧的常用手段：

+ 让分支条件按 warp 对齐，而不是按 lane 交错，例如用 ``threadIdx.x / 32`` 而不是 ``threadIdx.x % 2``
+ 把分支改成无分支写法，用乘法或三元运算符让编译器生成选择指令（predication）
+ 把同类工作集中到一起，例如按元素类型或大小把数据分段后再分派 kernel

occupancy
````````````````````````````````````````````````

occupancy 指 SM 上实际驻留的 warp 数占最大可驻留 warp 数的比例。它决定了有多少 warp 可以用来隐藏延迟，因此是调优时最常看的指标之一。

限制 occupancy 的资源有四类，取其中最紧的一项：

+ 线程数：每个 SM 最多 1536 个线程（sm_89），即 48 个 warp
+ 寄存器：每个 SM 有 65536 个寄存器，每线程用的越多，能驻留的线程越少
+ shared memory：每个 SM 共 100 KB，每个 block 最多 48 KB（opt-in 后可到 99 KB）
+ block 数：每个 SM 最多 24 个 block

以 block = 256 线程、每线程 32 个寄存器、不用 shared memory 为例：

.. code-block:: bash

    寄存器限制：65536 / (256 * 32) = 8 个 block
    线程限制：  1536 / 256       = 6 个 block
    block 限制：24 个 block
    → 实际驻留 6 个 block，即 1536 线程 / 48 warp，occupancy = 100%

如果每线程寄存器涨到 64，寄存器只剩 4 个 block，occupancy 降到 66.7%；如果每个 block 需要 48 KB shared memory，就只能驻留 2 个 block，occupancy 降到 33%。

运行时可以直接问编译器算好的结果，不用手算：

.. code-block:: cuda

    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, 0);
    int warps = blocks * 256 / prop.warpSize;

也可以用 ``__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)`` 告诉编译器"我至少要驻留几个 block"，让它主动限制寄存器用量；``nvcc -Xptxas -v`` 会打印每个 kernel 实际使用的寄存器数和 shared memory 大小。

需要强调的是 occupancy 不是越高越好。计算密集型 kernel 往往访存少、依赖链短，低 occupancy 也能跑满流水线；而寄存器用得多通常意味着更少的重复访存，盲目压低寄存器反而更慢。正确的做法是先测再调，具体流程见 :doc:`performance`。

kernel函数 [#cuda_kernel]_
------------------------------

CUDA对c++语言进行了拓展，使用kernel函数来定义在NVIDIA GPU上执行的代码。

示例代码（完整可运行版本见 ``examples/02_vector_add.cu``）：

.. code-block:: cuda

    // Kernel definition
    __global__ void vec_add(const float* a, const float* b, float* c, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            c[i] = a[i] + b[i];
        }
    }

    int main()
    {
        // ... 分配设备内存并拷贝输入数据 ...
        const int block = 256;
        const int grid = (n + block - 1) / block;
        vec_add<<<grid, block>>>(d_a, d_b, d_c, n);
        // ... 同步、拷贝结果回主机并释放内存 ...
    }

执行配置 ``<<<grid, block>>>`` 的三个部分：grid 维度、block 维度，以及可选的第三个参数——动态 shared memory 字节数；第四个参数是 stream，默认使用默认流。launch 是异步的，出错要单独用 ``cudaGetLastError()`` 检查，示例中的 ``CUDA_CHECK_LAST()`` 就是封装。

两点需要特别注意：

+ 线程的全局索引是 ``blockIdx.x * blockDim.x + threadIdx.x``；只用一个 block 时最多只能启动 1024 个线程，因此实际程序要按数据规模计算 grid 大小
+ 元素总数通常不是 block 大小的整数倍，必须加 ``if (i < n)`` 边界检查，否则会越界访问

grid-stride loop 与线程粗化
-----------------------------

前面所有例子都用 ``grid = (n + block - 1) / block`` ，让线程数等于元素数。写法简单，但在数据量大时并不划算：n = 16M、block = 256 需要 65536 个 block，而 GPU 同时只能驻留 SM 数 × 每 SM 驻留 block 数（RTX 4060 上是 24 × 6 = 144）个 block，其余 6 万多个 block 只是排队等待。

排队本身不慢，但它意味着 grid 尺寸和数据规模绑死：数据一变就要重算 grid，需要控制并发度时也无从下手。另一种写法是固定 grid 尺寸，让每个线程在循环里跨步遍历数据：

.. code-block:: cuda

    __global__ void scale(float a, const float* __restrict__ in,
                          float* __restrict__ out, int n) {
        const int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            out[i] = a * in[i];
        }
    }

这种 grid-stride loop 有三个直接好处：

+ grid 尺寸由硬件并行度而不是数据规模决定，一次 launch 可以处理任意大小的输入
+ 索引计算、边界判断这些固定开销被摊薄到多次迭代上（带宽受限的 kernel 里这点提升通常测不出来，但计算密集时有用）
+ 天然适配"grid 尺寸不能超过同时驻留 block 数"的场景，例如 :doc:`memory_model` 里的 cooperative launch

grid 该开多大？按"能同时驻留多少就开多少"，让运行时帮你算：

.. code-block:: cuda

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, scale, 256, 0);
    int grid = prop.multiProcessorCount * blocks_per_sm;

再往前一步是 **线程粗化** （thread coarsening）：让一个线程在一次循环里处理相邻的好几个元素（例如用 ``float4`` 一次搬 4 个），减少循环次数和索引开销，同时提高指令级并行。粗化程度不是越大越好，元素太多会降低可并行的线程数、增加寄存器压力，通常从 2 ~ 4 开始试。

什么时候不需要 grid-stride：元素数只有几千、kernel 的计算量远大于索引开销、或者需要让硬件完全自由地做负载均衡时，``(n + block - 1) / block`` 的写法更直观，也足够快。

``examples/13_grid_stride.cu`` 把三种写法放在同一份数据上对比：一次性覆盖、grid-stride、以及 grid-stride 加 ``float4`` 向量化。RTX 4060 Laptop 上 16M 元素实测，前两者都在 200 GB/s 上下、耗时几乎一致（约 1.03 ms vs 1.00 ms），只有向量化版本到 206 GB/s 左右。也就是说 grid-stride 本身**不提速**——这个 kernel 已经被显存带宽卡住，block 多到排队还是刚好铺满，结果都一样。它的价值在于把 grid 尺寸从数据规模里解耦出来，并为下面要讲的 cooperative launch 这类"grid 不能超过驻留上限"的场景做准备。向量化访存的细节见 :doc:`performance` 的访存优化一节。

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

.. [#cuda_kernel] https://docs.nvidia.com/cuda/cuda-c-programming-guide/#kernels
