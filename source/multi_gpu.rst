多卡编程
============

读这章之前，先确认两件前置知识：一是 :doc:`async` 的 stream 与 event 语义，多卡代码里所有的跨卡顺序都由流和事件表达，不会退回到整设备同步；二是 :doc:`memory_management` 的显存管理（尤其末尾的选型清单），"显存装不装得下"通常是决定要不要上多卡的第一道门槛，而分配方式直接决定了跨卡拷贝能不能真的异步。只用一张卡的读者可以只读「拓扑：先看连线再谈优化」和「工程建议」两节——前者讲清卡在机器里是怎么连起来的，后者的多数条目与卡数无关——设备管理、点对点访问、跨卡同步、集合通信四节可以直接跳过。

单卡能算完的活就别上多卡。跨卡通信的代价远高于卡内访存，而单卡自己往往还有大量没榨干的优化空间（见 :doc:`performance`）。真正需要多卡的情况只有两类：**显存装不下** （大模型、大网格）和 **单卡算力不够、且问题能切成独立子任务** （数据并行训练、参数扫描）。

多卡之所以值得单独成一章，是因为它换掉的不只是代码，还有判断标准。单卡优化问的是"同一块卡内的并行够不够"：占用率、bank conflict、显存带宽有没有打满，瓶颈在 SM 和显存带宽上，手段是改 kernel。多卡之后计算部分往往原封不动，新增的成本全在 **多块卡之间的通信** 上：瓶颈变成 PCIe/NVLink 的带宽与跨卡同步的延迟，手段变成改数据切分、改通信时机、改拓扑亲和性。单卡的指标全部达标、多卡仍然慢十倍，是完全正常的结果——因为单卡的性能问题能靠继续压 kernel 解决，多卡的性能问题只能靠"少搬、搬得对"解决。

本章讲 CUDA 层面的机制，顺序是按"从机制到工程"排的：设备怎么管理（当前设备是线程局部状态，对象绑定在哪块卡上）→ 拓扑（先看清物理连线，再谈优化空间）→ 点对点访问（怎么直接读写对方显存）→ 跨卡同步（用 event 表达跨设备顺序）→ 集合通信（把 AllReduce 这类模式交给 NCCL）→ 工程建议（一进程一卡、攒批通信、先做单卡基线）。至于分布式训练框架选型（DDP/FSDP、ZeRO、张量并行切分策略）属于框架层的话题，这里只在必要处点到。

如果预算有限，多卡优化的投入顺序建议是：**先查拓扑** ——一条 ``nvidia-smi topo -m`` 就能看出是不是在做跨 NUMA 的通信，成本最低、收益最大；**再减少通信次数** ——把多个小的 AllReduce 攒成一次，收益通常超过换算法；**最后才换通信库或调算法** ——NCCL 的 ring/tree 选择、通道数设定。反过来，上来就手写 P2P 拷贝或自建通信层，是这条路上最常见的浪费。

设备管理
------------------------------------

CUDA 的"当前设备"是 **线程局部** 状态，``cudaSetDevice`` 只影响调用它的那个线程。所有 CUDA 对象——显存指针、stream、event、module——都绑定在创建时所在的设备上，切换设备后继续用旧对象不会立刻报错，往往到某个 API 才炸，或者在 UVA 下"看起来能用但走的是慢路径"。所以多卡代码的惯例是：线程入口处 ``cudaSetDevice`` 一次，之后把"这块卡上的所有事"集中在一个函数里做完。

``cudaGetDeviceCount`` 返回的是 **进程可见** 的卡数，受 ``CUDA_VISIBLE_DEVICES`` 过滤；被过滤掉的卡在这个进程里等于不存在，编号也会重排（这既是隔离手段，也是"为什么我的 1 号卡变成了 0 号卡"的常见原因）。

.. literalinclude:: ../examples/20_multi_gpu.cu
   :language: cuda
   :start-at: // 1. 枚举设备
   :end-before: if (count < 2) {

在单卡机器上输出是这样（RTX 4060 Laptop）：

.. code-block:: text

    visible devices: 1
    [0] NVIDIA GeForce RTX 4060 Laptop GPU SMs=24 mem=  7.6 GB cc=8.9 pci=0000:01.0
    peer from 0: 0
    single GPU: peer-copy path skipped

P2P 矩阵的每一行是"源卡"，每一列是"目的卡"，``1`` 表示可以直接读写对方显存。双卡机器上这一行会多出一个 ``peer from 0: 0 1``。

拓扑：先看连线再谈优化
------------------------------------

卡间能力取决于物理连线，用 ``nvidia-smi topo -m`` 一眼就能看清（下表的"标识"列就是它第一列的输出）：

.. list-table::
   :header-rows: 1

   * - 标识
     - 含义
     - 单向带宽量级
   * - ``NV#``
     - 同一个 NVLink/NVSwitch 域内的第 # 条链路
     - 数百 GB/s（A100/H100 约 150~450 GB/s）
   * - ``PIX``
     - 同一 PCIe switch 下的不同端口
     - 受 PCIe 代数与 lane 数限制
   * - ``PXB``
     - 经过 PCIe bridge，跳数比 PIX 多
     - 略低于 PIX
   * - ``PHB``
     - 经过 host bridge，即同一个 CPU socket
     - PCIe 4.0 x16 约 25 GB/s
   * - ``SYS``
     - 跨 NUMA、跨 CPU socket，要过 CPU 间互连
     - 常常只有十几 GB/s
   * - ``NODE``
     - 同一 NUMA 节点内
     - 介于 PHB 与 SYS 之间

PCIe 单向带宽的算法是"每 lane 每代约 1 GB/s 再乘 0.99/0.98 的编码效率"：PCIe 4.0 x16 约 25 GB/s，x8 约 12 GB/s。这两个数字对比卡内显存带宽（本机 272 GB/s）小一个数量级，所以"跨卡搬一次数据"的代价约等于"卡内搬二十次"。多卡程序的第一原则就是 **少搬、批量搬**。

.. admonition:: 旁注 · 卡间连线是怎么变成瓶颈的
   :class: aside

   GPU 进入超算的标志性事件是 2010 年天河一号 A 登顶 TOP500：它用 CPU 加 GPU 的异构架构，把"加速器"正式放进了顶级系统的机柜里。从那时起，"卡算得快不快"之外多了一个问题——数据怎么送到卡上、卡与卡之间怎么交换。早期这些流量几乎全走 PCIe，本页拓扑表里的 PHB 与 SYS 就是那个年代的常态。

   2016 年 P100 世代开始，NVLink 作为卡间专用互连出现，替代 PCIe 承担 GPU 之间的直接通信；随后 NVSwitch 把同一台机器里的多块卡连成全互联，拓扑表里的 NV# 才成为最快的那一档。这张表之所以把 NV# 与 SYS 分开列，就是因为两条路径的带宽能差一个数量级，而带宽差多少，往往会直接把优化方向改掉。

   本章后面的所有优化（少搬、批量搬、按亲和性排序）都围绕同一个约束：不管连线多快，它总是比卡内显存带宽低一档，这个相对关系并没有因为 NVLink 而改变。

点对点访问
------------------------------------

``cudaDeviceCanAccessPeer`` 只回答"能不能"，真正开启要调用 ``cudaDeviceEnablePeerAccess``，而且 **方向是单向的**：``cudaSetDevice(0)`` 之后再 ``cudaDeviceEnablePeerAccess(1, 0)`` 表示"0 号卡可以访问 1 号卡"，反向需要再设一次。开启后两个能力同时生效：kernel 里可以直接解引用对端显存指针（UVA 下指针本来就是全局唯一的），``cudaMemcpyPeerAsync`` 走卡间直连路径。

.. literalinclude:: ../examples/20_multi_gpu.cu
   :language: cuda
   :start-at: // 2. 双向开启 peer access
   :end-before: // 3. 跨卡拷贝

接下来是最容易踩坑的一步：**跨卡拷贝要在目标设备的上下文里发起**。``cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, stream)`` 里的 stream 必须是目标设备上的流，否则参数校验会失败。

.. literalinclude:: ../examples/20_multi_gpu.cu
   :language: cuda
   :start-at: // 3. 跨卡拷贝
   :end-before: const float ms = time_ms(copy);

两个容易误解的点：

+ 不开启 peer access，``cudaMemcpyPeerAsync`` 依然能跑通，只是驱动会退化成经主机内存中转（staging），带宽掉到几个 GB/s 甚至更低。所以"能跑"不代表"开了"
+ peer access 是"当前设备 → peer"的能力，进程退出时自动回收；同一对设备重复开启会返回 ``cudaErrorPeerAccessAlreadyEnabled`` ，这是正常情况，示例里显式忽略了这个返回值

跨卡同步
------------------------------------

卡内同步用 stream 和 event（见 :doc:`async` 的 event 一节）。跨卡同步还是这两样东西，关键在于 event 可以跨设备等待：

.. code-block:: cuda

    // 示意：0 号卡算完，1 号卡再接着做。示例目录里没有对应文件
    cudaEvent_t ready;
    cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);

    cudaSetDevice(0);
    kernel_a<<<grid, block, 0, s0>>>(d_a);
    cudaEventRecord(ready, s0);

    cudaSetDevice(1);
    cudaStreamWaitEvent(s1, ready, 0);   // 1 号卡的流等 0 号卡的事件
    cudaMemcpyPeerAsync(d_b, 1, d_a, 0, bytes, s1);
    kernel_b<<<grid, block, 0, s1>>>(d_b);

要点：

+ 跨设备（以及跨进程）等待用的 event 要用 ``cudaEventDisableTiming`` 创建。带计时的 event 依赖设备侧的时间戳资源，不适合拿来做跨上下文的信号量
+ ``cudaStreamWaitEvent`` 只保证"顺序"，不保证"数据已经到账"——真正的可见性由 stream 上的拷贝或 kernel 完成顺序提供，所以 event 应该记录在 **产生数据的那条流** 上
+ 两个设备互相等待对方、而各自的等待点又在同一批 stream 上时，很容易做出循环依赖并死锁。跨卡调度尽量排成单向流水（0 → 1 → 2），而不是双向栅栏

集合通信：交给 NCCL
------------------------------------

手写"每块卡和所有其他卡交换一次"的代码很快就会失控，多卡训练/推理里的通信全部由 `NCCL <https://developer.nvidia.com/nccl>`_ 负责。它提供的是集合通信原语：

.. list-table::
   :header-rows: 1

   * - 原语
     - 语义
     - 典型用途
   * - ``ncclAllReduce``
     - 所有卡的输入归约后，每块卡都拿到完整结果
     - 数据并行训练的梯度同步
   * - ``ncclReduceScatter``
     - 归约后把结果切片，每块卡各持一片
     - ZeRO、张量并行
   * - ``ncclAllGather``
     - 每块卡的切片拼成完整张量，发给大家
     - 参数收集、序列并行
   * - ``ncclBroadcast``
     - 一块卡的数据发给所有卡
     - 权重初始化
   * - ``ncclAllToAll``
     - 每块卡给每块卡各发一份不同的数据
     - MoE、专家并行

最小调用骨架如下（需要链接 NCCL，示例目录里没有这个文件，因为它不是 CUDA Toolkit 的一部分）：

.. code-block:: cuda

    // 示意：单进程多卡的最小 AllReduce。编译需要 -lnccl
    ncclComm_t comms[ngpus];
    cudaStream_t streams[ngpus];
    ncclCommInitAll(comms, ngpus, devs);          // devs 是设备号数组

    for (int i = 0; i < ngpus; ++i) {
        cudaSetDevice(devs[i]);
        cudaStreamCreate(&streams[i]);
        ncclAllReduce(d_in[i], d_out[i], count, ncclFloat, ncclSum, comms[i],
                      streams[i]);
    }
    for (int i = 0; i < ngpus; ++i) {
        cudaSetDevice(devs[i]);
        cudaStreamSynchronize(streams[i]);
    }

NCCL 值得知道的几点：

+ 它自己在初始化时会检查并开启 peer access，也会根据拓扑选 ring 还是 tree 算法，不需要你再调 CUDA 的 P2P API
+ ring 算法下 AllReduce 的通信量是 ``2(N-1)/N × S`` （S 是数据量），N 越大越接近 2S；也就是说 **带宽消耗与卡数无关**，但延迟随卡数增加
+ 调试用 ``NCCL_DEBUG=INFO`` 启动，会打印选中的算法、通道数、每对卡的连接方式——多卡通信慢的时候，第一件事就是看这个输出里有没有意外出现 ``SYS``
+ PyTorch 的 ``torch.distributed`` （DDP/FSDP）底层就是 NCCL，``torchrun --nproc-per-node`` 启动的是一进程一卡

.. admonition:: 旁注 · NCCL 为什么成了默认答案
   :class: aside

   NCCL 最初就是为多卡通信单独做的库，目标不是造一套新 API，而是把 ring、tree 这些集合通信算法与拓扑探测打包在一起，让调用者不必自己判断"这两块卡之间该走哪条路"。peer access 检查、按拓扑选算法、按链路带宽分通道——这些正是手写多卡代码时最容易做错的部分，它都替你做了。

   它变成事实标准，很大程度上是被 PyTorch 带起来的：2016 年发布的 PyTorch 在转向分布式训练后，把 NCCL 选作了 ``torch.distributed`` 的 GPU 后端，DDP 与 FSDP 的梯度同步全落在它身上。于是"多卡能不能跑"在实践中常常等价于"这台机器上 NCCL 认不认得这套拓扑"。

   副作用是 NCCL 的输出成了排查多卡问题的第一现场。``NCCL_DEBUG=INFO`` 里意外出现的 SYS，往往比任何单卡 profiler 都更快地解释"为什么加了第二块卡反而更慢"。

工程建议
------------------------------------

+ **一进程一卡** 比单进程多线程多卡简单得多：不用自己处理设备绑定、错误传播和 host 侧争用。PyTorch 用 ``torchrun`` 、C/C++ 用 MPI 或 ``fork`` + ``CUDA_VISIBLE_DEVICES``
+ 跨卡通信次数比通信量更重要：把小的 AllReduce 攒起来做一次大的，收益远超换算法
+ 拓扑亲和性值得投入：让同 NVLink 组、同 PCIe switch、同 NUMA 节点的卡先通信
+ 多卡基准测试要小心：另一块卡上的任务、ECC、PCIe 链路的省电状态都会影响数字，跨卡带宽的测量结果经常比理论值低 20% 以上
+ 单卡程序升级成多卡之前，先确认它在一张卡上是高效的。多卡只会把单卡的浪费按卡数放大

.. seealso::

   + 多卡通信的完整示例与性能数据：`NCCL Tests <https://github.com/NVIDIA/nccl-tests>`_
   + 拓扑查询工具：``nvidia-smi topo -m`` 、``nvidia-smi topo -mp`` （带 PCIe 代数与 lane 数）
   + 单卡的带宽与占用率分析见 :doc:`performance` ；跨卡顺序依赖用到的流与事件见 :doc:`async`
