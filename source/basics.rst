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

这一节要建立的是一张硬件地图。没有它，两个误判几乎必然会发生：一是把 GPU 想成"24 个更强的大 CPU 核"，于是以为多开线程就等于多拿算力；二是把 ``<<<grid, block>>>`` 里的两个数字当成"任务的数量"，而不是"资源的申请单"。硬件实际做的事既不是把线程映射到核，也不是把任务平均切给各个 SM，而是资源记账：block 整块投给某个 SM，SM 从寄存器、片上存储、warp 槽位三份预算里扣账，扣不下的 block 排队等。

.. admonition:: "GPU" 这个词的来历
   :class: aside

   1999 年 NVIDIA 发布 GeForce 256，把它称作世界上第一颗 GPU。这个说法有具体的硬件背景：芯片上集成了固定的变换与光照（T&L）单元，把原本由 CPU 承担的三维几何计算接了过来。不过那时的显卡仍然只能通过图形 API 驱动，直到 2001 年 DirectX 8 引入可编程的顶点着色器与像素着色器，程序员才开始真正给这些核心写程序。

   这段历史正好解释了本节的分工：GPU 从出生起就是一台专职的吞吐机器，负责重复而规整的计算；CPU 负责控制流程、分支与不规则的部分。CUDA 没有改变这个分工，只是把图形 API 那层壳摘掉了。

**机制分三层：芯片、SM、显存。** 三层的共享范围完全不同，判断一条优化的收益时，先要落到具体某一层：

+ 芯片层：本机有 24 个 SM，每个 SM 都有自己的寄存器文件与片上存储，彼此不共享；全部 SM 共享的只有 L2（本机 32 MB）与显存。这一层解释了为什么 block 之间的交换远贵于 block 内：block 内可以走 shared memory 加 ``__syncthreads()`` ，block 之间只能落到 L2 或显存，还得配 fence（语义见 :doc:`memory_model` ）
+ SM 层：三份预算，都以 block 为单位发放——寄存器文件共 65536 个 32 位寄存器（256 KiB），shared memory 至多 100 KB，warp 槽位 48 个（也就是 1536 线程的上限）。其中 shared memory 与 L1 缓存共用同一块片上 SRAM，给 shared 划走多少，L1 就少多少
+ 显存层：位宽与频率在封装阶段就定死了，本机是 128-bit × 17 Gbps ≈ 272 GB/s；它与 SM 侧的 FP32 算力（24 × 128 × 2 × 2.1 GHz ≈ 12.9 TFLOPS，见 :doc:`performance` 的 Roofline 一节）一起，划出了这颗芯片在"算得多快"和"喂得多快"之间的分界

贴到代码上，"我改的这一行，硬件上发生了什么"是四个最常见的动作：

.. list-table::
   :header-rows: 1

   * - 代码里改的东西
     - 硬件上的后果
   * - ``block`` 的大小
     - 改变每个 block 占用的 warp 槽位数，同时改变每 block 的寄存器与 shared 需求（都是"每线程用量 × 线程数"）
   * - ``grid`` 的大小
     - 只改变 SM 上的排队长度，不改变同时驻留的 block 数
   * - 每线程寄存器用量（多留中间变量、``-maxrregcount`` ）
     - 直接改变一个 SM 放得下几个 block
   * - ``__shared__`` 数组的尺寸
     - 改变 shared 与 L1 的划分，同时改变每 SM 的 block 驻留数

还有一条发放粒度值得单独记：寄存器与 warp 槽位都按 warp 分配。block 内的线程数不是 32 的倍数时，尾巴上那个 warp 的空闲 lane 一样占槽位、占寄存器，所以 block = 100 的提交，硬件是按 4 个 warp、128 线程记账的。

三份预算还有一条硬边界：block 不能跨 SM 拆分。一个 block 声明的资源一旦超过单 SM 的任一上限，结果不是"降级执行"，而是 launch 直接失败——本机单 block 的 shared memory 默认上限 48 KB、opt-in 后 99 KB，再大一点会在启动时报 ``cudaErrorInvalidValue`` ；线程数超过 1024 同理。所以"把整个 tile 塞进一个 block 的 shared memory"这类做法，在 tile 尺寸上有一条与硬件绑死的天花板，调大 tile 之前先看这条线。

**判据：先算上界，再调参数。** 三份预算各给一个上界，取其中最小的那个：

.. code-block:: bash

    寄存器： 65536 / (block 线程数 × 每线程寄存器数)
    shared： 100 KB / 每 block 的 shared 字节数    # 单 block 默认上限 48 KB，opt-in 后 99 KB
    warp：   48 / (block 线程数 / 32)               # 且总数不超过 24 个 block

以本机、block = 256、每线程 32 个寄存器、不用 shared memory 为例：寄存器允许 8 个 block，warp 槽位只允许 6 个，于是每个 SM 驻留 6 个 block，全芯片 24 × 6 = 144 个 block 同时在跑，其余排队。144 这个数正是 ``examples/13_grid_stride.cu`` 运行时打印出来的 ``resident blocks`` ，也是后面 grid-stride 一节"grid 该开多大"的答案。

什么时候不必算：数据只有几千个元素、kernel 只跑一次，或者已经实测打到显存带宽的七成以上（例如 ``13_grid_stride`` 的 196 GB/s 对 272 GB/s 峰值）——这时驻留多少 block 都不是瓶颈，继续按预算精调没有收益。

**两个想当然。** 第一个是"block 越大越划算"，理由是同一个 block 内的线程能用 shared memory 和 ``__syncthreads()`` 协作，开销比跨 block 低，于是有人直接把 block 开到 1024。硬件上发生的事是：1024 线程 = 32 个 warp，而每 SM 只有 48 个槽位、1536 个线程上限，所以 **这颗 SM 只能驻留 1 个 block** （1536 / 1024 = 1）。整颗 SM 就退化成被一个 block 独占，块内任何 ``__syncthreads()`` 、任何尾部负载不均都会让 SM 空等；而 block = 256 时同一颗 SM 上并排放 6 个 block，彼此的等待能互相填补。这个差别在规整的、带宽受限的 kernel 上测不出来，但在靠延迟隐藏吃饭的 kernel 上很实在：可用的 warp 从 48 个掉到 32 个，等于少了三分之一的备用余量，一次访存长延迟、一段尾部负载不均就没人顶。把 ``13_grid_stride`` 里的 kernel 拿来，只改 block 参数去问 ``cudaOccupancyMaxActiveBlocksPerMultiprocessor`` ，本机的答案是：block = 128 / 256 / 512 时每 SM 都驻留满 48 个 warp，全芯片 288 / 144 / 72 个 block；换到 block = 1024 就只剩 24 个 block，每 SM 32 个 warp。

第二个是"shared memory 是免费的片上存储，能多要就多要"。它不免费，有两层账：一是与 L1 共用同一块 SRAM，二是按 block 整块扣账——一个 block 要 48 KB，这颗 SM 就只能放 2 个 block（100 KB 预算），哪怕线程数离上限还远。所以"把 tile 调大一点更快"在某些形状上会反过来变慢：tile 变大减少了全局访存，同时把驻留 block 数砍掉一截。tile 尺寸的实际取舍见 :doc:`patterns` 的矩阵乘一节。

下面三个小节按"执行单元、存储层次、版本号"依次展开这张地图。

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

.. admonition:: HBM 为什么出现在显存里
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

这是全书的地基。缺了这一层概念，人就会拿 CPU 多线程的心智模型去估 GPU 的耗时，而三个推论会同时错：以为"两个线程走不同分支，它们各走各的、互不影响"；以为"线程数翻倍，耗时减半"；以为"``if`` 里只有 16 个线程干活，耗时也该按 16 个算"。这三条在 CPU 上都成立，在 SIMT 上全不成立，原因都落在同一处——指令由 warp 发射，不由线程发射。

**机制在哪一层：寄存器按 lane 分，指令按 warp 发。** SIMT 的巧妙之处是语言层看不到任何向量化，全部工夫都在编译器和硬件里：

+ 寄存器是每个 lane 一份，不是向量寄存器。每个线程的局部变量各自独立，这是 SIMT 与 SIMD 最本质的差别：SIMD 的 16 个 lane 挤在同一个寄存器里、共享一个线程的控制流；SIMT 的 32 个 lane 各有各的寄存器，看上去确实是 32 个标量线程
+ 指令是每个 warp 一份。32 个 lane 共用一条取指与发射通路，一条指令的开销与有多少 lane 有效无关。这就是"线程级并行不减少指令条数"的物理来源，也是下面那个反例的全部原因
+ 推进顺序不作承诺。warp 内的 lane 何时推进、谁先谁后，硬件不给保证（Volta 之后连"32 个 lane 停在同一位置"都不再是硬性保证，见后面的 warp 与指令执行）。所以跨 lane 的数据交接必须显式同步，或改用 warp 原语，规则见 :doc:`memory_model`

从硬件看，SIMT 相当于"把 SIMD 的宽度藏起来"：一条 32 lane 的 warp 指令与一条宽向量指令做的是同一类事。差别在接口——写 AVX-512 要手工把数据打包进向量、单独处理尾巴、按 lane 重排；写 SIMT 只写一个标量函数，宽度由硬件给（32 是硬件常量，不是编译选项）。代价是语言层放弃了"不同 lane 各走一条控制流"的能力，这正是下面反例的来源。（同一颗 SM 里确实也有真正打包的指令，比如 ``__half2`` 上的 ``__hadd2`` ，那是横向的 2 路 SIMD，与 warp 无关。）

32 这个数也不是物理定律，而是折中：warp 越宽，一次发射覆盖的数据越多，但分支一摊薄浪费越大；越窄则调度开销与槽位数上不去。历史上 AMD 的 GCN 用 64 个 lane 的 wavefront，RDNA 又改回 32；NVIDIA 从 Fermi 起一直是 32，本机 ``prop.warpSize`` 打印的也是 32。写代码时不要把这个数写死：用 ``prop.warpSize`` 或 ``warpSize`` 常量推算，warp 原语的 mask 才不用跟着改。

另一条实用推论：一个 kernel 的同一份代码被所有线程执行，靠 ``threadIdx`` 区分角色，CUDA 里没有"主线程"这个概念。所以"只让第一个线程做某件事"必须显式判断，而代价仍按 warp 计——``if (threadIdx.x == 0)`` 这条分支花掉的是整个 warp 的一个发射周期，不是三十二分之一个。

**写下一行，硬件上对应什么。** 以最普通的逐元素 kernel 为例，``out[idx] = in[idx] * 2.0f`` 在 warp 上就是三条指令：一条从显存读、一条乘、一条写回，每条都作用在 32 个 lane 上。对应到硬件，三件事同时发生：

+ 一趟取指、一次发射，覆盖 32 个元素。SIMT 的算力就是这么来的：不是把一条指令做得更宽（那是向量机的路子），而是让一条普通指令同时驱动 32 份寄存器
+ 32 个 lane 各自从自己的寄存器里取操作数，寄存器文件在同一个周期被读出 32 份。这就是"寄存器按 lane 分"的实际含义，也是每线程寄存器用量能直接换算成每 SM 驻留量的原因
+ 三条指令串成依赖链（读 → 乘 → 写），每条要等上一条的结果。单个 warp 跨不过这几条指令的延迟，得靠别的 warp 顶上去——warp 之间怎么轮转是下一小节的事

**判据的量化：先估发射周期的下界。** warp 既然是计费单位，就能算出一个 kernel 在"指令发射"上的理论下界：

.. code-block:: bash

    warp 指令总数 = 线程总数 / 32 × 每线程指令数
    最低耗时      ≈ warp 指令总数 / (每 SM 每周期发射条数 × SM 数) / 时钟频率

本机每 SM 每周期发 4 条（这个 4 的来历见后面的 warp 与指令执行）、24 个 SM，合起来 96 条 lane 级指令每周期，时钟约 2.1 GHz。以 16M 元素的 saxpy 为例，每元素大致是两次读、一次乘加、一次写回加索引判断，约 10 条指令：``16777216 / 32 × 10 ≈ 5.2M`` 条 warp 指令，除以 96 得约 5.5 万个周期，即 26 µs 量级。而 ``13_grid_stride`` 实测在 1.0 ms 上下，差近 40 倍——差的那 40 倍全在等显存，不在算。先看发射下界、再看带宽上限，两个都不是瓶颈时才轮到调参数（带宽上限的判法见 :doc:`performance` 的 Roofline 一节）。

SIMT 里的并行因此分成两级，自由度和代价都不同：warp 内的 32 个 lane 被同一条指令流绑在一起，只能做"同指令、不同数据"的并行，交换数据要靠 ``__shfl_*_sync`` ；warp 之间没有这条约束，不同 warp 可以停在完全不同的代码位置，交换数据则要走 shared memory 加 ``__syncthreads()`` 。所以按 warp 分组来设计数据布局，通常比按线程逐个设计更省事——block 大小按 32 的倍数取、shared memory 里的 tile 按 lane 排，都是"以 warp 为单位"的直接后果（分组手段见后面的 warp 分歧与 :doc:`patterns` 的 warp 级原语一节）。

**判据：并行度与指令数是两个旋钮。** SIMT 把调优拆成两个互相独立的量，拧错了方向会白费功夫：

+ 加线程、加 block：只增加"同时在飞的 warp 数"，**一条指令也不省**。它有效的前提是 warp 槽位还没用满（每 SM 48 个 warp，上限与算法见后面的 occupancy 一节）；用满之后再开线程，只是让 block 排队
+ 让每个线程多处理几个元素：省下的是"每个线程交一次"的固定开销——索引计算、边界判断、循环控制，以及线程本身的建立；元素级的工作指令数并不会减少。它同时提高每线程的指令级并行，代价是每线程寄存器变多、可并行的线程数变少。后文的 grid-stride 一节会看到它在带宽受限时几乎不带收益：``13_grid_stride`` 的三种写法只差几个百分点
+ 怎么选：瓶颈在等访存（warp 大部分时间被阻塞），加 warp；瓶颈在指令发射（warp 不缺，指令条数本身多），让每个线程多干活。一个可操作的门槛是看 ncu 里的 stall 原因：以 Long Scoreboard（等访存）为主就加 warp，以 Wait（等依赖）为主就加 ILP。两条路都要先测再调，判断方法见 :doc:`performance` 的 Roofline 一节

两个旋钮并非互斥：让一个线程处理 4 个元素（粗化）再配上足够的 warp，是带宽受限 kernel 最常见的形状，``13_grid_stride`` 的 ``float4`` 版本就是这么组合出来的（207 GB/s，对它而言三个版本里最快）。要避免的是只拧其中一个旋钮，却指望另一个轴上的上限消失。

**反例与实测：有效工作量相同，耗时差一倍。** ``examples/08_warp_divergence.cu`` 里有两个 kernel，输入输出完全相同、标量代码几乎一样，只有循环次数与进入条件不同。下面是"均匀"的那个，每个线程做 ``kIters`` = 200000 次乘加：

.. literalinclude:: ../examples/08_warp_divergence.cu
   :language: cuda
   :start-at: // 无分歧版本：
   :end-before: int main()

对照的 divergent 版本把条件换成 ``lane < 16`` 、循环次数改成 ``2 * kIters`` ：同样 32 个线程，16 个 lane 干双份活，另外 16 个 lane 什么都不干，所以 **有效计算量完全相同** （32 × ``kIters`` == 16 × 2 × ``kIters`` ）。

按"32 个独立小 CPU"的模型推断，两者应该一样快。本机（RTX 4060 Laptop，每个 SM 起 2 个 block）实测：divergent 0.790 ms，uniform 0.397 ms，比值 1.99 倍。

差别的唯一来源是：divergent 版本的循环体在整个 warp 上执行了 ``2 * kIters`` 条迭代指令，其中一半 lane 被屏蔽。指令按 warp 计，被屏蔽的 lane 不产出结果，却照样占着发射周期。这就是"有效工作量"这种估算方式的失效点——在 SIMT 上估耗时，要看 **warp 执行的指令条数**，而不是 lane 的有效操作数。

顺带说一句示例为什么这样设置：它只在每颗 SM 上起 2 个 block（8 个 warp），离 48 个槽位的上限很远。这是刻意的——循环体是纯算术、没有访存，线程数一多反而会让两个版本都撞上别的上限，掩盖掉分歧本身的代价。要量一个机制，就把其他变量按到最低。

这条规则还有一个方向相反的推论：要减的是每个 warp 的指令条数，而不是"让所有 lane 都忙起来"。把 16 个 lane 的双份活重排成 32 个 lane 各干一份，指令条数减半；但如果只是给空闲的 lane 塞上游离工作、warp 的指令条数没变，耗时也不会变。分支为什么会摊薄吞吐、具体怎么改，见后面的 warp 分歧一小节。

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

这一小节讲的是 SM 内部"每个周期发生什么"。不把 warp 当回事，会同时误判三件事：以为"线程越多，同时执行的指令越多"（其实一颗 SM 每周期最多发 4 条 warp 指令，与开了多少线程无关）；以为"block 越大越划算"（1024 线程的 block 一次占掉 32 个 warp 槽位，这颗 SM 上只剩 1 个 block）；以为"warp 内的 32 个线程像 32 个独立线程那样各自推进"（它们挂在一条指令流上，分支一分岔就串行，见下一小节）。

**机制在哪一层：全在硬件，可以精确到周期。**

+ 切 warp：block 投到 SM 后，硬件按 threadIdx 的线性顺序（x 最快，其次 y、z）每 32 个切一个 warp。block = 256 → 8 个 warp；block = 100 → 4 个 warp，最后一个只有 4 个有效 lane
+ 槽位：每个 SM 有 48 个 warp 槽位（等于 1536 线程的上限）。一个 warp 从启动到退出一直占着它的槽位，所以一颗 SM 上同时在跑的 warp 不会超过 48 个
+ 调度器：SM 内有 4 个 warp 调度器，各管一组槽位（48 / 4 = 12 个 warp），每周期从自己那组里挑一个就绪 warp 发一条指令。于是每颗 SM 每周期最多发 4 条 warp 指令 = 4 × 32 = 128 条 lane 级运算。规格表上"128 个 FP32 core"与"4 个 warp 调度器"为什么总是成对出现，答案就在这个乘法里
+ 切换是免费的：被访存阻塞的 warp 不让出寄存器，调度器下一个周期换一个 warp 发射即可，没有保存/恢复上下文的动作。所以一个 warp 的等待可以直接被另一个 warp 的发射填上，切换本身不计成本，这也是 GPU 既不需要乱序执行、也不需要 CPU 那种大缓存来压延迟的原因
+ 寄存器账本：一个 warp 的寄存器用量 = 32 × 每线程寄存器数。本机 65536 个寄存器 / SM，于是每线程 32 个时够 64 个 warp（不构成限制），每线程 64 个时只够 32 个 warp（三分之二的槽位），每线程 128 个时只剩 16 个 warp
+ 发射的是"一条指令"：同一个 warp 的 32 个 lane 执行同一条指令、操作不同数据。内存访问也以 warp 为单位合并成事务，32 个 lane 访问连续地址只需一次，跨得越散事务越多（合并规则与向量化见 :doc:`performance` 的访存优化一节）

warp 内部还是顺序的：一条 warp 指令要等它依赖的寄存器就绪才能发射，warp 自己不乱序、也不会越过前面未完成的指令。GPU 掩盖延迟靠的是 warp 之间的轮转，而不是 warp 内部的乱序——这一点与 CPU 恰好相反，也解释了为什么"每线程多摆几个互相独立的累加器"能让少数 warp 也填满流水线，``examples/11_bank_conflict.cu`` 的计时循环就是这么写的：

.. literalinclude:: ../examples/11_bank_conflict.cu
   :language: cuda
   :start-at: // 用 4 个独立累加器
   :end-before: out[blockIdx.x * blockDim.x + threadIdx.x] = acc0 + acc1 + acc2 + acc3;

四个累加器互不依赖，四条访存可以同时在流水线里飞；只留一个累加器时，第二轮加法必须等第一轮的结果，换多少个 warp 也换不出第四条独立指令。顺带一提，一个 warp 的 32 个 lane 正好对上 shared memory 的 32 个 bank，这是 warp 宽度与硬件结构的另一处耦合（冲突机制见 :doc:`performance` 的 bank conflict 一节）。

**判据：攒够 warp，别攒大 block。**

+ block 取 32 的整数倍，128 / 256 最常用。本机 1536 线程的上限意味着 block = 256 时正好 6 个 block 填满 48 个槽位；block = 512 时只有 3 个；block = 1024 时只有 1 个
+ 尾部那个不满 32 的 warp 照样按满 warp 记账：block = 100 时要占 4 个槽位，第 4 个只有 4 个有效 lane，四分之三的槽位与发射周期白花。规模不大时这点浪费测不出来，但"block 取 32 的倍数"是零成本的
+ 每线程寄存器控制在 64 以内（``nvcc -Xptxas -v`` 会打印实际用量，``__launch_bounds__`` 可以反过来逼编译器压到某个值以内），否则第一个撞线的是寄存器预算而不是槽位
+ 真正驻留了多少 block、多少 warp，不要手算。``examples/13_grid_stride.cu`` 就是这么开 grid 的：

.. literalinclude:: ../examples/13_grid_stride.cu
   :language: cuda
   :start-at: cudaDeviceProp prop{};
   :end-before: std::vector<float> h_x(n, 1.0f);

本机运行时打印的是 ``24 SMs, resident blocks: 144`` ，即 24 × 6；144 个 block × 8 个 warp = 1152 个 warp，又正好等于 24 颗 SM × 48 个槽位。这不是巧合，而是"槽位总数"这个上限被摸到了。两个数都能自己复核：

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride                 # 打印 resident blocks
    nvcc -arch=sm_89 -std=c++20 -Xptxas -v -c examples/13_grid_stride.cu   # 打印每线程寄存器用量

后一条命令在本机对示例里的三个 kernel 分别报 34 / 24 / 10 个寄存器——这就是"每线程寄存器"这一栏的实际数量级，离 64 的红线还很远，也说明多数逐元素 kernel 的寄存器压力并不构成限制。

**延迟隐藏需要多少 warp。** warp 的价值在于填满流水线的空档：一个 warp 阻塞在访存上时，调度器切到别的就绪 warp 继续发射。需要多少 warp，取决于阻塞多久、每个 warp 有多少可以独立发射的指令。本机一次 global load 未命中的等待是几百个周期（量级见「内存层次」一节的表），如果每个 warp 的发指令间隔短于此，48 个 warp 也可能不够；反过来，每线程有大量互相独立的运算时，十几个 warp 就能把流水线填满。这就是 occupancy 一节"不是越高越好"的硬件原因：寄存器用量大的 kernel 只驻留 8 到 16 个 warp，却常常是最快的那个，判断依据应是 ncu 里的 stall 原因，而不是 occupancy 那个百分比。具体阈值与调法见 :doc:`performance` 。

**反例与实测：grid 开大并不会带来更多并行。** 想当然是"一元素一线程"：16M 个元素的 kernel 就开 65536 个 block，让 GPU 有最多的 warp 可挑。硬件上发生的事是：这些 block 里只有 144 个能同时驻留（24 SM × 6 block），也就是上面那 1152 个 warp；剩下六万多个 block 在队列里等，占不到任何槽位，也不会让任何一个周期多发射一条指令。排队本身不吃亏，但它把 grid 尺寸和数据规模绑死，还掩盖了"并行度早就用完"这件事。

``examples/13_grid_stride.cu`` 把两种 grid 放在同一份数据上量过：65536 个 block 的"一次性覆盖"写法 1.028 ms（195.9 GB/s），144 个 block 的 grid-stride 写法 0.984 ms（204.6 GB/s）。差别只有 4%，因为两个版本都已经贴在显存带宽上限附近（本机 272 GB/s），SM 侧的并行度早就够了——把 grid 开得更大既不增加 warp，也不减少 warp。

而真需要"多加并行"的场合往往相反：每 block 占满 shared memory 或寄存器时，一个 SM 只放得下 1 个 block、8 个 warp，这时减小资源占用（小 tile、少寄存器）比加 grid 有效得多。

**Volta 之后的细节。** 硬件支持独立线程调度（independent thread scheduling）以后，每个 lane 有自己的 PC 与调用栈，warp 内的线程可以各自推进到不同位置，"32 个 lane 停在同一位置"不再是硬件保证。为兼容旧代码，同一 warp 内的同步仍要 ``__syncwarp(mask)`` 显式写出，warp 原语的 mask 也从那时起变成必填（规则见 :doc:`memory_model` ）。实际执行中编译器仍会尽量把同一 warp 的分支收拢（reconverge），所以"同一条指令"在绝大多数时间依然成立——但它只是常见的性能事实，不再是可以依赖的语义。

.. admonition:: warp 这个词借自纺织
   :class: aside

   warp 的原义是织机上的经线：一组被平行拉直、由同一套提花机构统一抬落的线。拿它命名"同一指令流下的一组线程"相当贴切——32 个 lane 像经线一样并排前进，指令像梭子一样横穿而过。

   配套的术语也一起搬了过来：divergence 在纺织里同样有"线走岔"的意象，而分支一旦岔开，这 32 根线只能先走一条、再回来走另一条。

   这个比喻还有个技术上的后续：Volta 支持独立线程调度之后，"32 个 lane 必然在同一位置"不再是硬件保证，于是 NVIDIA 给 warp 原语统一加了 ``__sync`` 后缀，要求显式写出参与的 mask。

warp 分歧（divergence）
````````````````````````````````````````````````

如果一个 warp 内的线程走了不同的分支，硬件无法同时执行两条路径，只能先执行一条、把不满足条件的 lane 屏蔽掉，再执行另一条。此时 warp 的吞吐按分支数摊薄。

``examples/08_warp_divergence.cu`` 把这件事量化了出来：两个 kernel 的有效计算量完全相同，区别只是一个把工作放在按 lane 劈开的分支里，另一个所有 lane 均匀分担。

.. literalinclude:: ../examples/08_warp_divergence.cu
   :language: cuda
   :start-at: // 分歧版本：
   :end-before: // 无分歧版本：

代价的大小在这一节开头已经量过：divergent 0.790 ms 对 uniform 0.397 ms，1.99 倍，与"有一半 lane 始终闲置"的预期一致。要注意这个例子该出现的是 2.00 倍，而不是 32 倍——分歧只在 warp 内真的分裂的那一段付出代价，收尾的 ``out[idx] = acc`` 又能合并成一条完整的指令。摊薄的准确算法是"各分支的指令条数之和除以最长分支的指令条数"，两条各占一半的分支正好是 2 倍。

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

``examples/13_grid_stride.cu`` 把三种写法放在同一份数据上对比：一次性覆盖、grid-stride、以及 grid-stride 加 ``float4`` 向量化。RTX 4060 Laptop 上 16M 元素实测，前两者都在 200 GB/s 上下、耗时几乎一致（约 1.03 ms vs 1.00 ms），只有向量化版本到 206 GB/s 左右。也就是说 grid-stride 本身 **不提速** ——这个 kernel 已经被显存带宽卡住，block 多到排队还是刚好铺满，结果都一样。它的价值在于把 grid 尺寸从数据规模里解耦出来，并为下面要讲的 cooperative launch 这类"grid 不能超过驻留上限"的场景做准备。向量化访存的细节见 :doc:`performance` 的访存优化一节。

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

.. [#cuda_kernel] https://docs.nvidia.com/cuda/cuda-c-programming-guide/#kernels
