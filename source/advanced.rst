进阶主题
==============

多 GPU 编程
-------------

单卡能算完的活就别上多卡。跨卡通信的代价远高于卡内访存，而单卡自己往往还有大量没榨干的优化空间（见 :doc:`performance`）。真正需要多卡的情况只有两类：**显存装不下** （大模型、大网格）和 **单卡算力不够、且问题能切成独立子任务** （数据并行训练、参数扫描）。

这一节讲 CUDA 层面的机制：设备怎么管理、两块卡之间怎么访问对方显存、怎么跨卡同步、集合通信该交给谁。至于分布式训练框架选型（DDP/FSDP、ZeRO、张量并行切分策略）属于框架层的话题，这里只在必要处点到。

设备管理
~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

点对点访问
~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~

卡内同步用 stream 和 event（见 :doc:`examples` 的 event 一节）。跨卡同步还是这两样东西，关键在于 event 可以跨设备等待：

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
~~~~~~~~~~~~~~~~~~~~~~~~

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

工程建议
~~~~~~~~~~~~

+ **一进程一卡** 比单进程多线程多卡简单得多：不用自己处理设备绑定、错误传播和 host 侧争用。PyTorch 用 ``torchrun`` 、C/C++ 用 MPI 或 ``fork`` + ``CUDA_VISIBLE_DEVICES``
+ 跨卡通信次数比通信量更重要：把小的 AllReduce 攒起来做一次大的，收益远超换算法
+ 拓扑亲和性值得投入：让同 NVLink 组、同 PCIe switch、同 NUMA 节点的卡先通信
+ 多卡基准测试要小心：另一块卡上的任务、ECC、PCIe 链路的省电状态都会影响数字，跨卡带宽的测量结果经常比理论值低 20% 以上
+ 单卡程序升级成多卡之前，先确认它在一张卡上是高效的。多卡只会把单卡的浪费按卡数放大

.. seealso::

   + 多卡通信的完整示例与性能数据：`NCCL Tests <https://github.com/NVIDIA/nccl-tests>`_
   + 拓扑查询工具：``nvidia-smi topo -m`` 、``nvidia-smi topo -mp`` （带 PCIe 代数与 lane 数）

PTX 与内联汇编
-----------------

PTX（Parallel Thread Execution）是 NVIDIA 定义的虚拟指令集。``nvcc`` 编译 CUDA C++ 时先生成 PTX，再由 ``ptxas`` 针对具体架构编译成 SASS。理解这条流水线有两个实际用处：一是能判断"我写的 C++ 到底变成了什么"，二是遇到 C++ 表达不了的能力（异步拷贝、特殊寄存器、``ldmatrix`` 这类布局指令）时知道该往哪一层伸手。

编译流水线与产物
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 产物
     - 由谁产生
     - 特点
   * - PTX
     - ``nvcc`` 前端（cicc）
     - 虚拟指令集，与具体架构解耦；fatbin 里保留它用于跨架构兼容和 JIT
   * - SASS / cubin
     - ``ptxas``
     - 绑定具体 ``sm_XX``，是 GPU 真正执行的机器码
   * - fatbin
     - ``nvcc``
     - 把多个架构的 cubin 和 PTX 打成一个包嵌入可执行文件

常用命令：

.. code-block:: bash

    nvcc -ptx -arch=sm_89 kernel.cu -o kernel.ptx   # 只生成 PTX
    nvcc -cubin -arch=sm_89 kernel.cu -o kernel.cubin   # 生成 SASS
    cuobjdump -ptx  main        # 查看可执行文件里的 PTX
    cuobjdump -sass main        # 查看最终的 SASS
    nvdisasm main.cubin         # 反汇编 cubin
    nvcc -Xptxas -v ...         # 打印每个 kernel 的寄存器、共享内存、spill

``-arch`` 有两种写法，区别在于"给谁看"：``compute_89`` 是虚拟架构（决定能生成哪些 PTX 指令），``sm_89`` 是真实架构（决定 cubin 面向哪块硬件）。``-arch=sm_89`` 等价于 ``-gencode arch=compute_89,code=sm_89`` ；只想要 PTX 就写 ``-gencode arch=compute_89,code=compute_89`` 。PTX 指令的可用性是按 **虚拟架构** 卡住的：``cp.async`` 要求 ``compute_80`` 以上，``wgmma`` 要求 ``compute_90a`` ，写错了是编译期报错而不是运行期。

``-Xptxas -v`` 的输出值得每次都看一眼。把 ``examples/19_tensorcore_tf32.cu`` 编译一次：

.. code-block:: text

    ptxas info : Compiling entry function 'matmul_wmma_tf32' for 'sm_89'
        0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
    ptxas info : Used 40 registers, used 0 barriers, 388 bytes cmem[0]
    ptxas info : Compiling entry function 'matmul_fp32' for 'sm_89'
    ptxas info : Used 40 registers, used 1 barriers, 2048 bytes smem, 388 bytes cmem[0]

两条信息很有意思：Tensor Core 版本 **一个字节共享内存都没用** （它把分块交给了硬件，没有手写 ``__shared__`` 分块），FP32 版本则用了 2 KB 共享内存和 1 个 barrier。寄存器数决定了每 SM 能驻留多少 warp（占用率），spill 则是明确的性能警报——一旦出现 "spill stores"，说明寄存器压力过大，应该减小 unroll 或分块尺寸。

从 PTX 看内建函数做了什么
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

内建函数不是黑盒：``__shfl_down_sync`` 编译出来就是一条 ``shfl.sync.down.b32`` 。``examples/18_ptx_intrinsics.cu`` 用 inline PTX 手写了同一条指令，并逐位比对两者结果：

.. literalinclude:: ../examples/18_ptx_intrinsics.cu
   :language: cuda
   :start-at: // 用 inline PTX 的 shfl.sync.down.b32
   :end-before: __device__ __forceinline__ int warp_reduce_builtin

``nvcc -ptx`` 之后两种写法生成的指令长这样（截自本机输出）：

.. code-block:: text

    # __shfl_down_sync 展开后的 5 轮，clamp 与 mask 走了寄存器
    shfl.sync.down.b32 %r28|%p2, %r39, %r13, %r26, %r27;
    # inline PTX 版本，clamp 与 mask 是立即数
    shfl.sync.down.b32 %r11, %r39, %r13, 0x1f, 0xffffffff;

到了 SASS 层，两者都是同一条 ``SHFL.DOWN PT, R3, R2, 0x10, 0x1f`` 。差别只在编译器的寄存器分配上：内建函数把 clamp/mask 当成变量（也允许你传非 32 的情况），手写版本把它们固化成立即数。**结论：能用内建函数就用内建函数**，手写 PTX 的价值在于表达 C++ 表达不了的东西，而不是替代已有的 intrinsic。

特殊寄存器
~~~~~~~~~~~~~~~

PTX 可以直接读硬件里的特殊寄存器，这些寄存器在 C++ 里没有对应接口。常用的几个：

.. list-table::
   :header-rows: 1

   * - 寄存器
     - 含义
     - 典型用途
   * - ``%smid``
     - 当前 SM 的编号
     - 确认 block 分布、写调度实验
   * - ``%laneid``
     - warp 内的 lane 号（0~31）
     - 手写 warp 级逻辑
   * - ``%warpid``
     - SM 内的 warp 槽位号（不稳定，会被抢占迁移）
     - 调试用，不能拿来做同步
   * - ``%clock64``
     - SM 的周期计数器（64 位）
     - kernel 内细粒度计时
   * - ``%globaltimer``
     - 纳秒级全局时钟（跨 SM 同步）
     - 多 SM 之间的时间对齐

.. literalinclude:: ../examples/18_ptx_intrinsics.cu
   :language: cuda
   :start-at: // 读特殊寄存器
   :end-before: // 用 inline PTX 的 shfl.sync.down.b32

本机输出：

.. code-block:: text

    smid: 24/24 SMs used, SM clock 2100.0 MHz, clock64=..., laneid ok=1

顺带一提，SASS 里 ``%smid`` 落到了 ``S2R R11, SR_VIRTUALSMID`` （``S2R`` 就是"读特殊寄存器"），``%clock64`` 则是 ``CS2R`` 读 ``SR_CLOCKLO`` 再拼高位。用 ``%clock64`` 计时要注意它按 GPU 时钟周期计数，而 GPU 会动态调频，换算成秒必须用当时的实际频率。

cp.async：PTX 先于 C++ 的能力
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

数据从显存搬进共享内存，传统写法是 ``ld.global`` 到寄存器、再 ``st.shared`` 写下去，全程占用寄存器、并且线程要等数据真的到账才能继续。Ampere（sm_80）引入的 ``cp.async`` 把这段变成一条异步指令：源、目的、长度一次给全，**发射完立刻返回**，数据在后台直达共享内存。这是所有软件流水线（软件 pipelining）优化的基础。

.. literalinclude:: ../examples/18_ptx_intrinsics.cu
   :language: cuda
   :start-at: // 用 cp.async 把 global 数据搬进 shared
   :end-before: // 对照用的普通拷贝

三个细节：

+ shared 地址必须转成 32 位偏移，``__cvta_generic_to_shared`` 干这件事；直接用指针是编译不过的
+ ``cp.async.commit_group`` 把此前发射的异步拷贝打成一组，``cp.async.wait_group N`` 表示"最多还剩 N 组没落地"。这套分组语义是整个流水线调度的手柄
+ 长度只支持 4、8、16 字节，16 字节（``.ca`` 缓存策略）最快

本机实测（64 MB 的 ``float4`` 数据，144 个 block）：

.. code-block:: text

    cp.async       0.670 ms    200.4 GB/s  verify=PASS
    ld/st          0.673 ms    199.5 GB/s  verify=PASS

两者一样快——因为示例是"搬完立刻用"，``wait_group 0`` 把异步性抵消掉了。cp.async 的收益全部来自 **和计算重叠**，写法必须变成多阶段流水：

.. code-block:: cuda

    // 示意：两阶段流水。示例目录里没有对应文件，完整实现见 CUTLASS 或 cub
    cp_async(stage[0], src + 0);
    commit_group();
    for (int t = 0; t + 1 < n_tiles; ++t) {
        cp_async(stage[(t + 1) % 2], src + (t + 1) * CHUNK);   // 预取下一块
        commit_group();
        wait_group(1);                                        // 只等"上一组"
        __syncthreads();
        compute(stage[t % 2]);                                // 同时计算当前块
        __syncthreads();
    }

这也是为什么很多看起来"突然变快"的现代 kernel（FlashAttention、CUTLASS 的 GEMM）都长这个形状。CUDA 后来在 C++ 层补了对应接口：``cooperative_groups::memcpy_async`` 、``cuda::pipeline`` （``<cuda/pipeline>``），sm_90 更进一步有了 TMA（``cp.async.bulk`` ），用一条指令搬整个 2D tile，连地址计算都省了。

内联汇编的规则与陷阱
~~~~~~~~~~~~~~~~~~~~~~~~~

写 inline PTX 只要记住四件事：

+ **操作数约束符** 决定寄存器类别，写错就是编译错误或隐蔽的类型截断：

  .. list-table::
     :header-rows: 1

     * - 约束
       - 含义
     * - ``"r"``
       - 32 位整型寄存器
     * - ``"l"``
       - 64 位整型寄存器（指针、``%clock64`` ）
     * - ``"f"``
       - 32 位浮点寄存器
     * - ``"d"``
       - 64 位浮点寄存器
     * - ``"h"``
       - 16 位寄存器（``__half`` ）
     * - ``"=r"`` / ``"+r"``
       - 只写 / 读写
     * - ``"=&r"``
       - 只写且不与输入复用同一寄存器（early-clobber）

+ ``asm volatile`` 的 ``volatile`` 表示"不要优化掉、不要搬位置"。读特殊寄存器、写共享内存这类有副作用的指令必须加，否则编译器有权把它删掉
+ 需要防止编译器跨 asm 语句重排内存访问时，加上 ``"memory"`` clobber
+ 一条 asm 里塞多条有顺序依赖的指令是危险的：编译器只知道"整块 asm 是个黑盒"，插入的指令可能打乱你假定的顺序。一条 asm 一条指令最稳

最常见的坑是 **架构门控**：``cp.async`` 需要 sm_80、``ldmatrix`` 需要 sm_75、``wgmma`` 需要 sm_90a，写在高版本上编译错误，写在 ``-arch=sm_89`` 上则可能被 ptxas 拒绝。用 ``#if __CUDA_ARCH__ >= 800`` 包起来是标准做法，注意 ``__CUDA_ARCH__`` 在主机侧代码里是未定义的，必须在 ``__device__`` 函数或 kernel 内部判断。

.. tip::

   什么时候不要手写 PTX：当编译器已经能生成同样指令时。``__shfl_*_sync`` 、``__ldg`` 、``__fmaf_rn`` 、``__ballot_sync`` 这些内建函数生成的代码质量与手写一致，而且可读、可移植、能被工具分析。真正需要 inline PTX 的场合通常只有三类：特殊寄存器、C++ 还没暴露的新指令（新架构出来后的一两年窗口期）、以及需要精确控制指令排布的极致优化。

.. seealso::

   + `PTX ISA 文档 <https://docs.nvidia.com/cuda/parallel-thread-execution/>`_ ：指令集与版本对应关系
   + `Inline PTX Assembly <https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html>`_ ：约束符与常见写法

Tensor Core
------------

Tensor Core 的定位
~~~~~~~~~~~~~~~~~~~~~~~

Tensor Core 是专门做 **矩阵乘累加** 的硬件单元：一条 ``mma`` 指令完成一个小矩阵的 ``D = A × B + C`` ，这几个矩阵的元素分散在一个 warp 的寄存器里。它和 CUDA core 的关系不是"更快"而是"更省"——同样的浮点运算量，用 Tensor Core 只需要很少的指令发射和寄存器带宽。

代价是 **精度的可选项变少了**：Tensor Core 只接受特定格式的输入，格式决定了精度上限。这张表值得记住：

.. list-table::
   :header-rows: 1

   * - 格式
     - 指数位 / 尾数位
     - 数值范围
     - 相对误差量级
     - 可用架构
   * - FP32（CUDA core）
     - 8 / 23
     - 1e±38
     - 1e-7
     - 全部
   * - TF32
     - 8 / 10
     - 同 FP32
     - 1e-3
     - sm_80 起
   * - FP16
     - 5 / 10
     - ±65504
     - 1e-3（但容易溢出）
     - sm_70 起
   * - BF16
     - 8 / 7
     - 同 FP32
     - 1e-2
     - sm_80 起
   * - FP8（E4M3 / E5M2）
     - 4 / 3 或 5 / 2
     - 几十到几万
     - 1e-1 量级
     - sm_89 起
   * - INT8
     - 整数
     - -128~127
     - 精确（配合 scale）
     - sm_75 起

WMMA 编程模型
~~~~~~~~~~~~~~~~~~

Tensor Core 对外的 warp 级编程接口是 WMMA（Warp Matrix Multiply-Accumulate）。它以 ``16×16×16`` 的分片（fragment）为单位执行乘累加，要求矩阵维度是 16 的倍数。下面的 kernel 计算行主序的 ``C = A * B`` ，A 为 M×K 的 ``half`` ，B 为 K×N 的 ``half`` ，C 为 M×N 的 ``float`` ：

.. literalinclude:: ../examples/07_matmul_wmma.cu
   :language: cuda
   :start-at: namespace wmma
   :end-before: int main()

三个 API 的分工很清晰：``load_matrix_sync`` 把一块 tile 从显存/共享内存装进 fragment（硬件用 ``ldmatrix`` 完成），``mma_sync`` 做乘累加，``store_matrix_sync`` 把累加器写回。使用时注意：

+ ``load_matrix_sync`` 的最后一个参数是矩阵的 leading dimension，行主序下 A 是 K、B 是 N，传错会静默得到错误结果
+ 每个 warp 负责一个 ``16×16`` 的输出分块，所以 grid 是 ``(N/16, M/16)`` ，block 可以只给 32 个线程
+ 矩阵维度必须是 16 的倍数；不是的话要先 padding
+ ``store_matrix_sync`` 的 ``mem_row_major`` 决定写回时的布局，和 ``load`` 的 row/col 语义要匹配，否则得到的是转置后的结果
+ kernel launch 是异步的，D2H 拷贝前要有正确的同步

精度谱系：TF32 是性价比最高的那一档
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF32 是 Ampere 引入的"折中格式"：保留 FP32 的 8 位指数（所以范围不变），把尾数砍到 10 位（精度等于 FP16）。对深度学习来说这是几乎免费的一件事——改一个类型，算力翻几倍，收敛基本不受影响。

``examples/19_tensorcore_tf32.cu`` 把 FP32、TF32、FP16 三条路径放在同一份输入上对比，误差以 CPU 上的双精度结果为基准。TF32 版本的核心循环：

.. literalinclude:: ../examples/19_tensorcore_tf32.cu
   :language: cuda
   :start-at: // FP32 输入、TF32 运算
   :end-before: template <typename Launch>

注意片段的形状变成了 ``16×16×8`` （K 方向只有 8），并且载入之后必须显式调用 ``wmma::__float_to_tf32`` 把尾数舍掉——数据在 ``float`` 数组里，硬件不会替你猜你想用 TF32。

本机实测（M=N=K=512，RTX 4060 Laptop，20 次取平均）：

.. list-table::
   :header-rows: 1

   * - 路径
     - 耗时
     - 算力
     - 最大绝对误差
     - 最大相对误差
   * - FP32（CUDA core 分块）
     - 0.264 ms
     - 1.02 TFLOPS
     - 4.4e-07
     - 4.4e-07
   * - TF32（WMMA）
     - 0.073 ms
     - 3.69 TFLOPS
     - 3.9e-05
     - 3.9e-05
   * - FP16（WMMA）
     - 0.051 ms
     - 5.31 TFLOPS
     - 3.9e-05
     - 3.9e-05

三个值得说的现象：

+ **TF32 与 FP16 的误差逐位相同**。因为两者的有效位都是 11 位（10 位显式尾数 + 隐含位），这组输入量化到 TF32 和量化到 FP16 得到的是同一批数，累加又都是 FP32，结果自然完全一致。结论：TF32 不是"比 FP16 更准"，而是"和 FP16 一样准，但能装的数多得多"——真正的区别在范围，不在精度
+ **FP16 比 TF32 快 40%**，原因不在硬件：TF32 的片段在 K 方向只有 8，同样的问题要做两倍的 ``mma`` 指令，而指令发射和 fragment 载入的开销没减半
+ **5.31 TFLOPS 离硬件峰值还差一个数量级**。Ada 架构的 FP16 Tensor Core 吞吐量级是 CUDA core FP32 的 8 倍（本机 FP32 峰值约 13 TFLOPS，即百 TFLOPS 量级）。这个 demo 一个 warp 只管一个 16×16 输出块，数据复用太低、没有多阶段流水，所以只发挥了几十分之一。想接近峰值需要的是 128×128 级别的 block tile、swizzled 共享内存、``cp.async`` 流水线——也就是 CUTLASS 和 cuBLAS 已经写好的东西

.. note::

   做数值敏感的计算（迭代求解、累加几万个元素的物理量）时，TF32 的 1e-3 相对误差可能被逐步放大。判断标准不是"单次误差多大"，而是"理论误差在这个问题的容忍范围内吗"。深度学习之所以敢用，是因为梯度本身噪声就比这个大。

再往下：mma.sync、WGMMA 与 TMA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

WMMA 是 C++ 层的封装，它下面是 PTX 的 ``mma`` 指令族。手写 ``mma.sync`` 需要自己安排 fragment 在寄存器里的分布，典型形态是：

.. code-block:: cuda

    // 示意：一个 m16n8k8 的 TF32 矩阵乘累加，示例目录里没有对应文件
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

配套还要用 ``ldmatrix`` 把共享内存里的 tile 按硬件需要的布局装进寄存器（``.x4`` 一次装四个 8×8 分块），并在共享内存里做 swizzle 以避免 bank conflict。这一层的工作量很大，收益是把 K 方向的步长、累加器数量、流水深度全部捏在手里。演进路线大致是：

+ Volta（sm_70）：``mma`` 出现，WMMA API 同步推出
+ Ampere（sm_80）：TF32/BF16 支持，``ldmatrix`` 、``cp.async`` 补齐流水线
+ Hopper（sm_90）：``wgmma.mma_async`` 让 **整个 warpgroup** （128 线程）协作算一个更大的块，累加器可以留在共享内存里；TMA（``cp.async.bulk`` ）和线程块集群（thread block cluster）配合，把跨 SM 的共享内存访问变成可能
+ Blackwell（sm_100）：继续加大分片、引入 tcgen05 系列指令

除非你在写库，否则不建议手写这一层。合理的路径是：先确认 cuBLAS/cuDNN 能不能满足（能就别自己写），需要融合/自定义布局时用 CUTLASS 或 CUTE 搭，最后才考虑手写 ``mma.sync`` 。

什么时候值得用 Tensor Core
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

先做算术强度估算（见 :doc:`performance` 的 Roofline 一节）：每字节访存要做多少次浮点运算。Tensor Core 把计算单元的吞吐提高了近一个数量级，于是 **瓶颈更快地从算力转到带宽**。经验判断：

+ 矩阵乘、卷积这类天然高复用的算子：值得，而且应该直接用 cuBLAS/cuDNN
+ 元素级运算、归约、扫描：不值得，它们本来就卡在带宽上
+ 小矩阵、形状奇怪（非 16 倍数）、batch 为 1 的推理：先量一下 padding 和 layout 转换的代价，很多时候打平甚至更慢
+ 精度敏感的场景：先跑 FP32 基线，再逐档降精度（TF32 → BF16 → FP16 → FP8），每一档都校验最终指标而不只是单步误差

.. seealso::

   + `Programming Tensor Cores in CUDA 9 <https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/>`_ ：WMMA 的官方导览
   + `CUTLASS <https://github.com/NVIDIA/cutlass>`_ ：生产级 GEMM 实现，也是学习分块与流水线的最好材料
   + 硬件微架构细节（Tensor Core 内部如何组织、SM 的 warp scheduler 与发射）见工作区的 ``gpu_internal`` 项目
