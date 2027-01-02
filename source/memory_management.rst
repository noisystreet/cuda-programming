内存管理进阶
==================

:doc:`api` 的内存管理一节讲的是"有哪些分配接口、参数怎么填"。本章往下走一层：同样是显存，为什么有的分配方式能让拷贝和计算真正重叠，有的会在首次访问时卡住几十毫秒，有的能反复申请释放而不掉性能。这几种差别都来自"内存归谁管、什么时候付账"，而不是接口名字。

先给一张总览，后面逐节展开：

.. list-table::
   :header-rows: 1

   * - 接口
     - 物理位置
     - 谁可以直接访问
     - 主要代价
   * - ``cudaMalloc``
     - 显存
     - GPU
     - 主机侧不可解引用，必须显式拷贝
   * - ``cudaMallocHost`` / ``cudaHostAlloc``
     - 主机物理页锁定的内存
     - CPU；加 ``cudaHostAllocMapped`` 后 GPU 也能读
     - 分配慢、不可换出，过量会拖慢整机
   * - ``cudaMallocManaged``
     - 可在两侧迁移
     - 两侧用同一个指针
     - 页错误与迁移开销由驱动决定，不可控
   * - ``cudaMallocAsync``
     - 从内存池切分
     - GPU
     - 需要 CUDA 11.2 及以上，按 stream 顺序生效
   * - ``cuMemCreate`` 系列
     - 显存，手动映射到虚拟地址
     - GPU
     - 代码量最大，但控制粒度最细

page-locked 主机内存
------------------------

``cudaMemcpyAsync`` 只有在主机侧指针是 **page-locked** （又称 pinned、锁页）内存时才是真正异步的。原因很直接：普通 ``malloc`` 出来的内存，操作系统有权随时把它换出到磁盘或挪动物理页，DMA 引擎拿到的物理地址可能中途失效；锁页内存承诺"物理页不动"，DMA 才能放心地后台搬运，主机线程在拷贝还在进行时就能继续往下跑。

用普通 ``std::vector`` 配 ``cudaMemcpyAsync`` 不会报错，但驱动会退化成"先把数据拷到内部锁页缓冲区，再发起异步拷贝"，并且这次调用往往在返回前就把主机线程卡住了——异步语义没了，还多了一次内存拷贝。这是异步流水线最常见的失效原因。

``examples/04_streams_pipeline.cu`` 用 ``cudaMallocHost`` 分配收发缓冲：

.. literalinclude:: ../examples/04_streams_pipeline.cu
   :language: cuda
   :start-at: // 异步 memcpy 需要 page-locked
   :end-before: for (int i = 0; i < kTotal; ++i) {

锁页内存的分配代价很高（驱动要向操作系统申请并锁定一批物理页，常是普通 ``malloc`` 的数十倍），所以惯例是 **只在启动阶段分配一次、长期复用**，不要在热循环里反复 ``cudaMallocHost`` / ``cudaFreeHost``。

``cudaHostAlloc`` 提供几个标志，比 ``cudaMallocHost`` 灵活：

.. list-table::
   :header-rows: 1

   * - 标志
     - 作用
   * - ``cudaHostAllocMapped``
     - 把这块内存同时映射进设备地址空间，kernel 可以直接读写（zero-copy）
   * - ``cudaHostAllocPortable``
     - 所有 CUDA 上下文都能用，而不是只对分配它的那个上下文有效
   * - ``cudaHostAllocWriteCombined``
     - 写合并，主机写快、主机读慢；适合"主机只写、GPU 只读"的输入缓冲

开了 ``cudaHostAllocMapped`` 之后，设备侧指针用 ``cudaHostGetDevicePointer`` 取。在 64 位 Linux 上启用了统一虚拟地址（UVA）的设备上，两者数值相同，``cudaHostGetDevicePointer`` 直接返回原指针——但代码里显式调用一次是好习惯，否则换到不支持 UVA 的环境会静默地拿到错指针。

.. warning::

   zero-copy 不等于"免费"。GPU 读主机内存要过 PCIe，单向带宽只有十几 GB/s，比显存带宽低一个数量级以上。它适合"数据量小、访问次数少、想省掉一次显式拷贝"的场景（例如 kernel 参数、标志位、结果回传），不适合当大数组的常规通路。

.. admonition:: 旁注 · 让网卡直接读显存
   :class: aside

   锁页内存的价值不止于 DMA。2009 年前后，NVIDIA 与 InfiniBand 厂商（Mellanox 等）合作推出 GPUDirect，让网卡用 RDMA 把数据直接写进 GPU 显存，绕开主机内存这一次中转。前提正是本节说的那件事：这块内存的物理页被锁住、地址对设备可见。

   这条路径在 HPC 里几乎是必需品。天气预报、油气勘探、分子动力学这些应用在成百上千张卡上跑，节点之间靠 InfiniBand 通信；如果每条消息都要走"网卡 → 主机内存 → 显存"，带宽和延迟都要付两遍。NCCL 做多卡集合通信时也沿用这条路径：同机走 NVLink，跨机走 GPUDirect RDMA。

   回到本节：这些能力的地基都是同一句承诺——物理页不动，设备就能自己搬。

统一内存
------------

``cudaMallocManaged`` 返回的指针在主机和设备上都合法。驱动把这块地址空间标记为"可按需迁移"，第一次被某一侧访问时触发 **页错误**，由驱动把对应的页搬过去。这套机制让代码可以先跑通再谈优化——不用到处传两个指针，也不会因为漏了一次拷贝而算错。

代价是"什么时候付这笔搬迁的账"由驱动决定，主机线程无法预期。``examples/24_unified_memory.cu`` 用 256 MB 数据把四种情况摆在一起量了一遍：

.. literalinclude:: ../examples/24_unified_memory.cu
   :language: cuda
   :start-at: // 1. 首次让 GPU 读
   :end-before: std::cout << std::format("gpu read, 含页错误迁移

本机（RTX 4060 Laptop，256 MB，grid = SM 数 × 16）实测：

.. list-table::
   :header-rows: 1

   * - 场景
     - 耗时
     - 说明
   * - GPU 首次读，含页错误迁移
     - 52.3 ms
     - 逐页迁移，远慢于显式拷贝
   * - 数据已在显存，再次读
     - 1.25 ms
     - 与 ``cudaMalloc`` 分配的显存同速
   * - ``cudaMemPrefetchAsync`` 回主机后再读
     - 45.1 ms
     - 迁移成本没有消失，只是被显式化了
   * - ``cudaMemAdvise(SetReadMostly)`` + prefetch
     - 1.25 ms
     - 驱动在显存保留只读副本，不再逐页迁移

四行里只有第一行和第三行值得记住：**统一内存的慢，全慢在迁移上**。数据稳定驻留在一侧之后，访问速度与普通显存没有区别。所以性能敏感的代码要么让数据一开始就在正确的设备上，要么用 ``cudaMemPrefetchAsync`` 提前搬、把迁移和计算重叠起来。

``cudaMemAdvise`` 是给驱动的提示，它不改变正确性，只影响驱动的搬页策略：

+ ``cudaMemAdviseSetReadMostly`` ：声明以只读为主。驱动可以在显存里放副本，多个访问者不必来回搬；写之前要 ``UnsetReadMostly`` 撤销，否则驱动要处理副本失效
+ ``cudaMemAdviseSetPreferredLocation`` ：指定首选位置（某块 GPU 或主机），页错误时优先迁到这里
+ ``cudaMemAdviseSetAccessedBy`` ：声明"这块 GPU 会访问它"，驱动可以提前建立映射

示例里把"设备位置"和"主机位置"封装成了两个小函数：

.. literalinclude:: ../examples/24_unified_memory.cu
   :language: cuda
   :start-at: // CUDA 13 起 prefetch/advise
   :end-before: __global__ void scale_kernel

.. note::

   CUDA 13 起 ``cudaMemPrefetchAsync`` 和 ``cudaMemAdvise`` 不再接受裸设备号，改为用 ``cudaMemLocation`` 描述目标位置（``type`` 取 ``cudaMemLocationTypeDevice`` 或 ``cudaMemLocationTypeHost`` ，``id`` 是设备号），签名变为 ``cudaMemPrefetchAsync(ptr, bytes, location, flags, stream)`` 。按老签名写会直接编译失败。

什么时候用统一内存：原型阶段、数据结构复杂（指针套指针，比如树和链表）且遍历模式不可预测、或者数据量超过显存需要靠驱动做超额分配（oversubscription）。什么时候不用：数据量大且访问模式固定——这时显式 ``cudaMalloc`` + ``cudaMemcpy`` 的每一次搬迁都在你的控制之下，比"偶尔卡 50 ms"更容易优化。

.. admonition:: 旁注 · 从"两个指针"到"一个指针"
   :class: aside

   统一内存不是一开始就有的。CUDA 4（2011 年）先做了统一虚拟地址（UVA），让主机与设备的指针落在同一套地址空间里；到 CUDA 6（2014 年）才把 ``cudaMallocManaged`` 这种"一个指针两边用"的托管内存做成正式特性，按页迁移的机制也是那时铺下的。在此之前，跨设备的数据结构要手工修补指针，是出了名的麻烦。

   显存本身也在同期换代。此前显卡一直用 GDDR，位宽大、频率高，但颗粒焊在 PCB 上，引脚数和功耗都受限。HBM 由 AMD 与 SK 海力士等推动、经 JEDEC 标准化，2015 年前后随 AMD 的 Fiji 一代显卡首次商用，做法是把多层 DRAM 堆叠起来、通过硅中介层贴近 GPU；NVIDIA 从 2016 年的 P100 起改用 HBM2。更大的容量和位宽，正是"数据全放进显存、靠驱动管迁移"这套思路越来越可行的背景。

   所以本节那些 ``cudaMemPrefetchAsync`` 与 ``cudaMemAdvise`` 的调优手段，本质上是在替驱动补上它看不到的信息：数据接下来会在哪一侧、会不会被写。

内存池：``cudaMallocAsync``
------------------------------

``cudaMalloc`` / ``cudaFree`` 每次都要进驱动、改页表，``cudaFree`` 还会隐式同步设备。对"每轮迭代申请一块临时缓冲"的写法，这部分开销可以直接吃掉大部分运行时间。``examples/25_malloc_async.cu`` 在 4 MB 大小上对比两种方式，各跑 2000 轮：

.. literalinclude:: ../examples/25_malloc_async.cu
   :language: cuda
   :start-at: // 1. cudaMalloc / cudaFree
   :end-before: std::cout << std::format("cudaMalloc+cudaFree

本机实测：``cudaMalloc`` + ``cudaFree`` 约 92.6 µs/轮，``cudaMallocAsync`` + ``cudaFreeAsync`` 约 0.64 µs/轮，约 145 倍。倍数会随分配大小和驱动版本变化，但"差两个数量级"这个结论很稳定。

``cudaMallocAsync`` 快的原因不是它更聪明，而是它 **不在每次调用时真的去要内存**：驱动维护一个内存池，分配就是从池里切一块，释放就是还回池里。它还有两个语义上的关键点：

+ **按 stream 排序**。``cudaMallocAsync(ptr, bytes, stream)`` 和 ``cudaFreeAsync(ptr, stream)`` 都是排在 stream 上的操作，和自己 kernel 在同一条 stream 里天然有序，所以"kernel 还在跑就 free"是安全的——真正的回收发生在 stream 走到那一步之后
+ **跨 stream 复用要自己建顺序**。池里的内存被另一条 stream 拿到时，驱动不会替你等前一条 stream 上的 kernel 跑完；要么用 event 建立依赖，要么用 ``cudaStreamWaitEvent`` 显式串起来，要么依赖池的 ``cudaMemPoolReuseFollowEventDependencies`` 属性

池只会变大不会自动变小，长期运行的服务要主动回收，否则显存会被历史峰值锁住：

.. code-block:: cuda

    // 示意：设置释放阈值，并把空闲内存还给系统。示例目录里没有对应文件
    cudaMemPool_t pool = nullptr;
    cudaDeviceGetDefaultMemPool(&pool, 0);

    // 池里保留多少字节不还给系统（0 表示全部归还）
    uint64_t threshold = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
    // 立即把空闲块归还给操作系统
    cudaMemPoolTrimTo(pool, 0);

.. tip::

   从 CUDA 11.2 起 ``cudaMalloc`` 本身也走内存池后端（可通过 ``cudaMemPoolAttrReservedMemCurrent`` 观察），所以"用 ``cudaMalloc`` 反复分配"在部分版本上已经不像以前那么慢。判断依据是自己量一次，而不是记结论。

虚拟内存管理（VMM）
------------------------

再往下一层是 CUDA 的虚拟内存管理接口，对应驱动 API 里的 ``cuMem*`` 系列。它把"申请物理显存"和"占用虚拟地址"拆成两步，中间可以自由映射：

.. code-block:: cuda

    // 示意：保留虚拟地址 -> 申请物理内存 -> 映射 -> 授权。示例目录里没有对应文件
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    size_t granularity = 0;
    cuMemGetAllocationGranularity(&granularity, &prop,
                                  CU_MEM_ALLOC_GRANULARITY_MINIMUM);

    CUmemGenericAllocationHandle handle;
    cuMemCreate(&handle, bytes, &prop, 0);      // 申请物理显存

    CUdeviceptr ptr = 0;
    cuMemAddressReserve(&ptr, bytes, granularity, 0, 0);   // 占虚拟地址
    cuMemMap(ptr, bytes, 0, handle, 0);                    // 映射

    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(ptr, bytes, &access, 1);     // 授权给这块 GPU

释放的顺序相反：``cuMemUnmap`` → ``cuMemAddressFree`` → ``cuMemRelease`` 。长度和偏移必须是 ``cuMemGetAllocationGranularity`` 给出的粒度的整数倍，否则调用直接失败。

日常写 kernel 不需要用到这一层，它解决的是几类特定问题：

+ **自研分配器**：一次性 ``cuMemAddressReserve`` 一大段地址，按需 ``cuMemMap`` 物理内存，实现"地址连续、物理按需"的缓冲，适合做显存池或环形缓冲
+ **同一块物理内存映射到多个地址** （aliasing）：例如不拷贝地把一块显存解释成不同形状的张量
+ **跨进程共享**：``cuMemExportToShareableHandle`` / ``cuMemImportFromShareableHandle`` 配合 IPC，比 ``cudaIpcGetMemHandle`` 更细粒度
+ **按需增长的巨型缓冲**：先占住地址空间，用多少映射多少，避免"申请不到连续大块"的碎片问题

.. admonition:: 旁注 · 地震成像为什么要那么大的显存
   :class: aside

   油气勘探的地震成像（reverse time migration）是"显存越大越好"的典型用户：它把地表接收到的地震道反传进一个速度模型，正传与反传的波场逐时间步做互相关成像。工程上为了不把波场反复写回磁盘，常想把整段波场留在显存里，一步几百 MB 乘以几千步，单卡根本放不下，于是只能分块检查点、用重算换显存。

   医疗影像走的是另一条路：CT 的滤波反投影、MRI 的非均匀傅里叶重建，单次变换的数据量不算大，但一个检查有几百上千层切片，服务必须常驻、连着几周稳定运行。

   两类需求正好落在本节接口的两侧：前者要"先占住巨大地址空间、按需映射物理页"，对应 VMM 的分段映射；后者要反复分配释放又不产生碎片，对应上一节的内存池。日常写 kernel 用不到这一层，但要交付一个长跑服务，分配策略就是可靠性问题。

对齐、超额分配与 OOM
--------------------------

几条容易踩的规则：

+ ``cudaMalloc`` 返回的指针按 256 字节对齐，满足 ``float4`` / ``double2`` 等 16 字节向量类型的要求；自己用 ``malloc`` 再偏移出来的指针不保证对齐，向量化访存会直接报错或悄悄退化
+ ``cudaMallocPitch`` 为二维数组补齐行跨度（pitch），保证每一行的起始地址对齐；手算 ``width * sizeof(T)`` 当 stride 时，宽度不是 2 的幂就容易错位
+ 分配失败返回 ``cudaErrorMemoryAllocation`` ，并且 **会让后续的 ``cudaGetLastError`` 一直返回同一个错误**，直到显式 ``cudaGetLastError()`` 清掉。所以分配失败后要么立刻处理，要么先清错误码再继续
+ ``cudaMemGetInfo(&free, &total)`` 查的是"这块卡当前还能分配多少"，不是"我的进程用了多少"——多进程共享一张卡时，这个数字会被邻居影响
+ 显存碎片无法通过"总量足够"来排除：碎片化严重时，一个中等大小的连续分配也可能失败。长期运行的服务用内存池（``cudaMallocAsync``）正是为了避开这个问题

统一内存让"超额分配"成为可能——分配量可以超过显存，驱动把暂时不用的页挪回主机。但这不是免费的午餐：一旦工作集真的超过显存，kernel 会在执行中不断触发迁移，性能可能在几十倍的量级上塌掉。**超额分配只适合"峰值短暂超过显存"的场景，不适合"常态超过显存"** 。

选型清单
------------

回到最实际的问题——手头这块缓冲该用哪种方式：

+ 数据量大、访问模式固定、只在一侧用：``cudaMalloc`` + ``cudaMemcpy`` ，把拷贝写进流水线（见 :doc:`async` ）
+ 需要异步拷贝的主机缓冲：``cudaMallocHost`` 或 ``cudaHostAlloc`` ，启动时分配一次，长期复用
+ 数据结构复杂、开发期想先跑通：``cudaMallocManaged`` ，性能敏感处再补 ``cudaMemPrefetchAsync`` 和 ``cudaMemAdvise``
+ 热循环里反复申请释放：``cudaMallocAsync`` ，并给池设好释放阈值
+ 要自己做分配器、跨进程共享或做地址别名：``cuMem*`` 系列

.. seealso::

   + 内存层级与访问速度的硬件背景见 :doc:`basics`
   + 拷贝与计算怎么重叠、stream 的调度语义见 :doc:`async`
   + 统一内存的官方说明：`Unified Memory Programming <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#um-unified-memory-programming-hd>`_
   + 内存池的设计与调优：`CUDA Memory Pool <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-pools>`_
