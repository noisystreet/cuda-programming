进阶主题
==============

这章剩下的两条主线，都是"在同一块卡里再往下贴近硬件一点"。第一条是想看穿编译器在干什么：``nvcc`` 把 CUDA C++ 编成 PTX，再由 ``ptxas`` 针对具体架构落成 SASS，想知道"我写的这行代码到底变成了什么指令"、或者需要 C++ 表达不了的能力（特殊寄存器、``cp.async`` 、``ldmatrix`` 这类指令），就得往这一层伸手。第二条是想用专用硬件：Tensor Core 用一条 ``mma`` 完成一个小矩阵的乘累加，同样的浮点运算量它省的是指令发射和寄存器带宽，代价是精度格式的可选项变少、误差量级变粗。

多卡编程已独立成章：见 :doc:`multi_gpu` 。那是另一套判断标准——瓶颈从 SM 与显存带宽换成 PCIe/NVLink 带宽与跨卡同步，调优手段从"改 kernel"变成"改数据切分与通信时机"，和本章的内容放在一起会互相干扰。想沿着"卡怎么连、卡之间怎么通信"继续读的，直接去那一章；只打算把单卡跑到头的，读完本章这两条线就够了。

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

.. admonition:: 没人给你 SASS 的说明书
   :class: aside

   PTX 是 NVIDIA 公开定义的虚拟指令集，有完整文档；而 ``ptxas`` 落下去的 SASS 从来没有正式手册。这意味着"最终机器码长什么样"只能靠 ``nvdisasm`` / ``cuobjdump -sass`` 反汇编出来读，指令的语义、编码与调度规则要靠实践去推。

   这条路被社区走通过。maxas 是早期最有名的尝试，作者 Scott Gray 靠逆向把 Maxwell 一代的 SASS 逐条摸清，用来自动生成高度调优的 GEMM；后来的 turingas 等项目延续了同样的做法。它们不是玩具——在某些场景下，按逆向结果排布指令确实能超过编译器的默认输出。

   对日常工作的意义很实际：把 SASS 当作验证手段（确认生成了预期指令、没有意外多出几条），比试图把它背下来收益高得多。真正需要读透它的时候，通常已经到了要写库的阶段。

从 PTX 看内建函数做了什么
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

内建函数不是黑盒，但也不是白盒：``__shfl_down_sync`` 写成一行函数调用，你看不出它变成几条指令、clamp 与 mask 是立即数还是寄存器、有没有多发一个谓词。这类"看不见"正是性能判断最容易失手的地方——把指令问题误判成访存问题，然后花一天去调访存。好在 CUDA 的内建函数与 PTX 指令基本是一一映射的，所以把 kernel 编成 PTX 读一眼，比自己猜便宜得多。

``examples/18_ptx_intrinsics.cu`` 把这条对应关系做成了一次可执行实验：同一个 warp 归约写两遍，一遍用 ``__shfl_down_sync`` ，一遍用 inline PTX 手写 ``shfl.sync.down.b32`` ，两份结果逐位比对。

.. literalinclude:: ../examples/18_ptx_intrinsics.cu
   :language: cuda
   :start-at: // 用 inline PTX 的 shfl.sync.down.b32
   :end-before: __device__ __forceinline__ int warp_reduce_builtin

``nvcc -ptx`` 之后，两种写法的差别只在操作数从哪来（截自本机输出）：

.. code-block:: text

    # __shfl_down_sync：clamp 与 mask 走寄存器 %r26/%r27，并多一个谓词输出
    shfl.sync.down.b32 %r28|%p2, %r39, %r13, %r26, %r27;
    # inline PTX：clamp 与 mask 是立即数，不取谓词
    shfl.sync.down.b32 %r11, %r39, %r13, 0x1f, 0xffffffff;

那个多出来的 ``|%p2`` 不是噪声。``shfl.sync`` 的谓词输出告诉你"源 lane 是否落在 mask 里"，而内建函数的语义包含"越界时返回自己的值"，所以它需要这个标志才能把结果拼对；手写版把 mask 写死成全 1、不取谓词，等于在断言"整个 warp 都在场"。这个断言在 Volta 之后不再自动成立——独立线程调度允许 warp 内部的线程各自走在不同分支上，此时写死 mask 拿到的是未定义的结果，而编译器不会拦你。**手写 PTX 的真正代价不在性能，在语义。**

再往下看 SASS 就没有悬念了。两个版本在同一份反汇编里一共 10 条 ``SHFL.DOWN PT`` ，delta 从 ``0x10`` 一路常数折叠到 ``0x1`` ，逐条同形；``ptxas -v`` 给整个 ``warp_sum`` 的账单是 14 个寄存器。也就是说，"手写 PTX 更快"在这个例子上完全落空：寄存器分配、指令选择、常数折叠，编译器做得和你一样好。示例跑出来的校验也印证了等价性——warp0 的归约和 90，与主机侧参考值 90 一致，两条路径逐位相同（PASS）。

同一份示例里的其余内建函数也服从同一张映射表，认出它们就不用读文档：

+ ``__ballot_sync`` → ``vote.sync.ballot.b32`` ，``__syncwarp`` → ``bar.warp.sync``
+ ``__popc`` / ``__brev`` → ``popc.b32`` / ``brev.b32`` ，这两条在 SASS 里就是单条指令，设计位运算算法时可以直接按指令数估算开销
+ ``__ldg`` → ``ld.global.nc`` ，``__fmaf_rn`` → ``fma.rn.f32`` （编译器不加 ``__fmaf_rn`` 也可能自己融合，但融合与否受 ``-fmad`` 影响）

那这一层到底什么时候值得下来？答案是当某个动作在 C++ 里没有类型能描述的时候。``ldmatrix`` 是最好的例子：它做的事是把共享内存里若干个 8×8 的 tile 按 ``mma`` 要求的寄存器布局分发到 32 个 lane——结果不是一个数组，而是每个 lane 各自拿到一份不规则的碎片，没有任何 C++ 类型能表达"这个 lane 拿到这几行这几列"。所以它只能以汇编形式存在，``wmma::load_matrix_sync`` 也只是把它藏起来了而已。

.. code-block:: cuda

    // 示意：ldmatrix 从共享内存装 A 分片。示例目录里没有对应文件
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(saddr));

一旦你自己安排共享内存布局（用 swizzle 避开 bank conflict）、自己控制 K 方向的步长，wmma 那层封装就不够用了，必须下来写这几行——这条路在本章后面「再往下：mma.sync、WGMMA 与 TMA」一节展开。同类的东西还有 ``cp.async`` 与特殊寄存器，分别见下面两节。

回到判据，可以收成三句话：

+ 编译器已经能生成的指令，用内建函数：``__shfl_*_sync`` 、``__ldg`` 、``__fmaf_rn`` 、``__ballot_sync`` 生成的代码与手写一致，而且可读、可移植、能被工具分析
+ C++ 还没有出口的新指令，只能手写：``cp.async`` 在 Ampere 上出现时、``wgmma`` 在 Hopper 上出现时，都是这段窗口期
+ 需要精确控制指令排布（寄存器复用、双发射配对、避免多余的 ``MOV`` ）的极致优化，才值得先读 SASS 再倒推着写 PTX

还要分清两个检查工具的职责：

+ **查语义看 PTX** ：有公开文档、与架构解耦，能确认"生成了哪条指令"
+ **数指令看 SASS** ：没有文档，但只有它告诉你最终是几条、要不要额外的搬运

上面那个 shfl 例子里，PTX 层的差别是"寄存器还是立即数"，SASS 层的结论是"完全一样"；只查其中一层，都会得出片面的判断。

同一份示例里还有第二个反例，见下面的「cp.async」一节：一条异步指令本身并不带来速度，收益全部来自"和计算重叠"。两个反例合起来是一条经验：新指令的收益不在指令本身，而在它允许你重排的那部分时间。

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

.. admonition:: 新指令总是先在 PTX 里出现
   :class: aside

   "先有 PTX 指令、过一两年才有 C++ 封装"是 CUDA 的一贯节奏。``cp.async`` 在 Ampere 上一开始只能写 inline PTX，之后才有了 ``cuda::pipeline`` 与 ``cooperative_groups::memcpy_async`` ；``wgmma`` 在 Hopper 上同样是先给 PTX，再由 CuTe 之类的高层抽象暴露出来。所以"要不要会写 inline PTX"这个问题，答案取决于你是否正处在那段窗口期里。

   这个节奏也是生态壁垒的一部分：新硬件特性总是先在自家工具链里可用，其他方案得等抽象层跟上。跨厂商的 OpenCL 胜在通用，但新特性跟进慢、生态分散；SYCL 用现代 C++ 做抽象，起点更高；AMD 的 ROCm/HIP 与 CUDA 源码高度相似，迁移时语法改动常常很小，难的是库与调优工具；Intel oneAPI 走的是同一类思路。国内厂商做 GPGPU 时，硬件指标之外最重的负担同样落在软件栈与库生态上。

   回到本章：某个新硬件特性值不值得为它专门写 inline PTX，本质上是在问这个特性当前有没有可靠的 C++ 出口。有就等，没有就自己写。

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

这一节要回答的不是"怎么用 Tensor Core"，而是"它什么时候真的更快、快的那部分从哪来"。本机（RTX 4060 Laptop，sm_89）上一份手写的分块 FP32 GEMM 在 512³ 上跑到 1.01 TFLOPS；按 24 个 SM、每个 SM 128 条 FP32 流水线、2.1 GHz 的规格估算，峰值约 13 TFLOPS。差的那一截里，一部分是访存没喂饱，另一部分就是"每周期一条乘加"这个发射上限本身。Tensor Core 换的正是后一条：一条 ``mma`` 指令让一个 warp 一次完成 16×8×16 个乘加，把两千次乘加折叠进一条指令。关键在"载荷"——它不减少浮点运算的总量，只减少这些运算要经过多少个发射槽。

不用它的代价可以直接量出来。同一个 512³ 的问题，FP32 路径 0.264 ms，TF32 0.073 ms，FP16 0.051 ms——算法一字未改，只换了输入格式和做乘加的单元。这是"专用单元值多少钱"的直观刻度，也是本章所有取舍的起点。

代价是精度的可选项变少。Tensor Core 只接受特定输入格式，格式决定尾数与指数位，也就决定了误差量级和数值范围；具体档位与选择见下面「精度谱系」一节。

这件事也解释了为什么靠编译器优化到不了同一量级。把循环展开、把寄存器压满，可以减少重复计算，但发射槽是固定的：每个 SM 每周期能发出的浮点指令数由流水线数量定死，展开只改变"每条指令干多少活"，不改变"一共能发多少条"。一条 ``FFMA`` 在整个 warp 上是 32 个乘加，一条 ``HMMA.16816`` 是 2048 个，差 64 倍——Tensor Core 提的不是频率，是每条指令的载荷。

机制要分三层看，本章按从高到低走：

+ ``wmma::`` API：用"矩阵分片"思考，fragment 内部的元素分布由硬件定义、对使用者不可见
+ PTX：``wmma.load`` 与 ``mma.sync`` 这一级才露出每个 lane 持有哪些元素，``ldmatrix`` 、``cp.async`` 也只能在这一层表达
+ SASS：``ptxas`` 最终落成 ``HMMA`` 与矩阵搬运指令，是"编译器到底生成了什么"的唯一证据

这三层对应三类不同的问题：写不出来（不知道该把哪些元素放进哪个 fragment）、看不出（不知道 C++ 最后生成了哪条指令）、改不动（不知道瓶颈在指令还是在访存）。后面的小节按这个顺序展开：WMMA 编程模型讲第一层，``mma.sync`` 与 WGMMA 讲第二层，精度谱系讲格式怎么选。

判据最终落到三个问题上：精度能不能降、形状够不够规整（维度是不是 16 的倍数）、现成的库能不能覆盖。本机 512³ 上 FP32 是 1.01、TF32 是 3.68、FP16 是 5.31 TFLOPS，而同规模的 cuBLAS 是 7.26 TFLOPS（见 :doc:`libraries` ）——手写 WMMA 排在最后一名。所以本章的目标不是"自己写一个更快的 GEMM"，而是能判断库为什么快、自己的 kernel 差在哪一层。矩阵乘本身的分块见 :doc:`patterns` ，库的取舍见 :doc:`libraries` ，这两件事这里都不重复。

只想要速度、不打算改 kernel 的读者，读完「精度谱系」一节就可以回到 :doc:`libraries` ：那一章的结论是"能用 cuBLAS 就别自己写"，本章后面两节回答的是另一个问题——它为什么快，以及我自己的版本差在哪一层。

最后交代一句本机的边界：下面出现的形状与精度都以 sm_89 为准。WMMA 在这一代上覆盖 ``half`` 、``bfloat16`` 、int8、TF32 与 ``double`` ，具体形状见后面的分片表；FP8 虽然有硬件，却没进 WMMA 的接口。同理，Hopper 的 ``wgmma`` 与 Blackwell 的 ``tcgen05`` 在这里只作为路线图出现——这台机器的 ISA 上没有那些指令，写了也无从验证。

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

WMMA 之所以存在，是因为 ``mma`` 指令的操作数不是一个"矩阵"，而是 32 个 lane 各自持有的若干个寄存器。硬件规定了"第 i 个 lane 的第 j 个寄存器对应矩阵里的哪个元素"，这套对应关系在 PTX 文档里以布局图的形式给出，并且随指令形状（m16n8k8、m16n8k16）、操作数位置（A、B、C）和行/列主序各不相同。手写的话，每换一次形状就得照着图重新推一遍下标；推错不会有任何报错，只会算出一个错的结果。WMMA 把这层布局包进 ``fragment`` ，让你按"16×16 的分片"思考。

下面的 kernel 计算行主序的 ``C = A * B`` ，A 为 M×K 的 ``half`` ，B 为 K×N 的 ``half`` ，C 为 M×N 的 ``float`` ：

.. literalinclude:: ../examples/07_matmul_wmma.cu
   :language: cuda
   :start-at: namespace wmma
   :end-before: int main()

``fragment`` 的关键特征是"不透明"。它只对外暴露 ``num_elements`` 和一个 ``x[]`` 数组，元素索引与 ``(row, col)`` 的映射既没写进文档，也不保证跨架构稳定。所以它只能整体装、整体算、整体存；一旦你想按语义访问某个元素，就说明已经在做 WMMA 不该做的事。``examples/19_tensorcore_tf32.cu`` 里那段遍历所有元素做 ``__float_to_tf32`` 的写法，正是这个约束下唯一安全的做法：既然不知道哪个下标对应哪一行，就对全部元素做同一个变换。

三层之间的对应关系可以逐级验证。``nvcc -ptx`` 之后，``load_matrix_sync`` 与 ``mma_sync`` 是这样的（m16n16k16 那一档，本机 sm_89；第二条的操作数列表做了截断）：

.. code-block:: text

    wmma.load.a.sync.aligned.row.m16n16k16.global.f16
        {%r27, %r28, %r29, %r30, %r31, %r32, %r33, %r34}, [%rd15], %r18;
    wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32
        {%f82, ..., %f89}, {%r27, ..., %r34}, {%r36, ..., %r43}, {%f145, ..., %f138};

这两条是 PTX 指令集里名副其实的指令，但它们只声明"装一块 16×16×16 的 A"、"做一次 16×16×16 的乘累加"，由几条机器指令实现完全交给 ``ptxas`` 。再用 ``cuobjdump -sass`` 往下看一层：载入落到 ``MOVM.16.MT88`` （矩阵搬运），乘累加落到 ``HMMA.16816.F32`` 。名字里的数字就是形状——一条 ``HMMA.16816`` 干 16×8×16，一条 ``HMMA.1684`` 只干 16×8×4。本机反汇编看到的计数是：fp16 kernel 里 10 条 ``HMMA.16816.F32`` ，TF32 kernel 里 12 条 ``HMMA.1684.F32.TF32`` 。这就是"TF32 比 fp16 慢 40% 而不是慢一倍"的机制解释：WMMA 层要多做一倍 ``mma_sync`` ，落到 SASS 是四倍数量的 HMMA，而发一条 HMMA 的固定开销并不因它装的乘加少而减少。

回头再看编译流水线一节那份 ``ptxas -v`` ：WMMA 版本 0 字节共享内存，这不是优点，而是"没有数据复用"的直接证据——每个 warp 都自己去全局内存取它那两块 16×16 输入，取来只算一次。寄存器侧的账单印证了同一件事：``07`` 的 kernel 用掉 42 个寄存器，``19`` 的 fp16 版本同为 42、TF32 版本 40，这些几乎全给了 fragment 与地址计算，没有一分花在 tile 缓冲上。想提高复用就得自己加 ``__shared__`` 和多级流水，而那已经不是 wmma 这一层能替你做的事。

参数层面有四个容易踩的点：

+ ``load_matrix_sync`` 的最后一个参数是 leading dimension，行主序下 A 是 K、B 是 N，传错不报错，只是静默算错
+ 每个 warp 负责一个 16×16 输出块，grid 是 ``(N/16, M/16)`` ，block 给 32 个线程即可
+ 维度必须是 16 的倍数，不是的话先 padding——padding 的代价要算进"值不值得"里
+ ``store_matrix_sync`` 的 ``mem_row_major`` 与 ``load`` 的 row/col 语义要匹配，否则拿到的是转置后的结果

停在 wmma 这一层还是继续往下，取决于三个限制。**形状**：sm_89 的 WMMA 只有 16×16×16、32×8×16、8×32×16、16×16×8、8×8×4 五种，前三种输出区都是 256 个数，更大的 warp tile 只能自己拆成多次调用。**粒度**：分片固定在一个 warp 上，K 方向的步长、累加器个数、流水级数都没有旋钮。**格式**：FP8 在这一代已有硬件，却没进 WMMA 的 ``precision`` ，想用只能去写 ``mma.sync`` 。反过来说，只要目标是把一个规整的矩阵乘跑起来、或者做教学与原型，wmma 就是最省事的一层，手写 ``mma.sync`` 在这里只会多出错误机会，不会多出性能。

形状与格式的对应关系（本机 ``crt/mma.h`` 里实际给出的特化）：

.. list-table::
   :header-rows: 1

   * - 分片
     - 输入类型
     - 累加类型
   * - ``16×16×16`` 、``32×8×16`` 、``8×32×16``
     - ``half`` 、``bfloat16``
     - ``float`` 或 ``half``
   * - ``16×16×16`` 、``32×8×16`` 、``8×32×16``
     - ``signed char`` 、``unsigned char`` （int8）
     - ``int``
   * - ``16×16×8``
     - ``wmma::precision::tf32``
     - ``float``
   * - ``8×8×4``
     - ``double``
     - ``double``

此外还有 ``wmma::experimental`` 下的几种低位宽特化（8×8×32 的 s4/u4、8×8×128 的 b1），它们不保证跨版本稳定，生产代码里很少直接依赖。

精度在这一层怎么选，分界线在"范围"而不是"精度"。``half`` 的范围是 ±65504，溢出直接变 inf，所以激活值、梯度这类可能长到几千的量要么做 scale、要么换 ``bfloat16`` ；``bfloat16`` 的指数宽度与 FP32 相同、尾数只有 7 位，宁可丢精度不丢范围；TF32 最省事，数据仍然是 ``float`` 数组，只在装进 fragment 之后舍掉尾数，是从 FP32 代码迁移成本最低的一档。下一节的实测会说明 TF32 与 ``half`` 在有效位上其实同档，真正的差别只有范围。

最后是一个反例，也是这一节最值得记住的一条："用上 Tensor Core 就会更快"在这里不成立。``07`` 在 256³ 上 PASS、最大误差 0.0000，一切看起来正常；同一份 kernel 放到 512³ 只有 5.31 TFLOPS（``19`` 的 fp16-wmma 行），而同规模、完全不用 Tensor Core 的 cuBLAS FP32 是 7.26 TFLOPS（见 :doc:`libraries` ）。用了专用单元反而慢 27%，原因是数据复用太低：一个 warp 管一个 16×16 块、block 只有 32 个线程，每轮两次 load 一次 mma，A/B 的每个元素几乎只被用一次。Tensor Core 的吞吐只有在"同一块数据被反复使用"时才兑现，而那需要 block 级 tile、swizzled 共享内存和 ``cp.async`` 流水——正是 :doc:`libraries` 里 CUTLASS 那串模板参数在做的事。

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

.. admonition:: Tensor Core 的几代与应用侧的需求
   :class: aside

   Tensor Core 在 Volta（2017）上首次出现，第一代只支持 FP16 输入；Ampere（2020）加入 TF32 与 BF16，还引入结构化稀疏；Hopper（2022）加上 TMA、``wgmma`` 与 FP8；Blackwell（2024）继续把精度下探到 FP4。每一代的主线都是同一件事：让单位面积硅片在单位时间里完成更多乘累加，代价是数值格式一档比一档粗。

   把这条路线一路推下去的，是应用侧的需求。cuDNN 在 2014 年发布，专门服务深度学习，把卷积与 RNN 映射到当时的硬件上；2016 年发布的 PyTorch 又让大量研究者默认站在这些库上——于是新硬件特性只要被 cuDNN 或 cuBLAS 用上，很快就出现在所有框架里。反过来这也解释了本节那句"先确认 cuBLAS/cuDNN 能不能满足"：它们在替你消化硬件迭代的复杂度。

   所以这一节真正的结论不是"用 Tensor Core 更快"，而是"精度可以换速度，但要有人算清楚换到哪一档仍然安全"。

.. seealso::

   + `Programming Tensor Cores in CUDA 9 <https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/>`_ ：WMMA 的官方导览
   + `CUTLASS <https://github.com/NVIDIA/cutlass>`_ ：生产级 GEMM 实现，也是学习分块与流水线的最好材料
   + 硬件微架构细节（Tensor Core 内部如何组织、SM 的 warp scheduler 与发射）见工作区的 ``gpu_internal`` 项目
