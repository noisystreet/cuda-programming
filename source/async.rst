异步执行与并发
====================

CUDA 的默认行为是"看起来同步，实际异步"：kernel launch 立刻返回，主机线程继续往下跑。理解哪些调用会强制同步、同步发生在什么粒度上，是让拷贝、计算、主机逻辑真正重叠的前提。本章讲 stream、event、流优先级、CUDA Graph 和主机侧并发；至于"为什么要重叠"，见 :doc:`performance` 的带宽与 launch 开销两节。

异步是从哪里开始失效的
--------------------------

主机侧和 GPU 是两套独立的执行单元，中间是一条命令队列。异步的意思是"主机把命令写进队列就返回"，真正的执行由 GPU 在之后完成。有三种情况会让这个设计失效：

+ 调用了 **同步版 API** ，主机被卡住直到 GPU 完成
+ 在 **pageable 内存** 上做异步拷贝，驱动悄悄加了中转，异步性丢失（原因见 :doc:`memory_management` 的 page-locked 内存一节）
+ 用了 **legacy 默认流**，它和所有其他流之间都要求互相等待

常用的隐式同步点：

.. list-table::
   :header-rows: 1

   * - 调用
     - 同步范围
   * - ``cudaMemcpy`` / ``cudaMemset``
     - 阻塞主机，直到这次拷贝完成；同步版拷贝还会顺带等前面的 kernel
   * - ``cudaDeviceSynchronize``
     - 等整个设备上的所有流
   * - ``cudaStreamSynchronize``
     - 只等一条流
   * - ``cudaEventSynchronize``
     - 等到某个 event 记录的位置
   * - ``cudaFree`` / ``cudaMalloc``
     - 传统实现会做设备级同步（内存池实现下不再如此，见 :doc:`memory_management` ）
   * - ``cudaMemcpyAsync`` （目标指针是 pageable 内存）
     - 实际退化为同步，异步语义丢失

.. tip::

   在性能敏感的循环里，只要看到 ``cudaDeviceSynchronize`` 就要问一句"这里的等待是必要的吗"。多数情况下它能被换成"只等某条流"或"只等某个 event"。整设备同步的真正合理场合只有一处：程序收尾、或者要计时整段流程。

stream 的语义
----------------

stream 是命令队列，语义只有两条：

+ 同一条 stream 内的操作 **严格按提交顺序执行**
+ 不同 stream 之间的操作 **可以并发**，具体能不能重叠由硬件资源和依赖关系决定

CUDA 明确列出了四类互相独立、因而可以并发的活动：

+ 主机端计算
+ 设备端的 kernel 执行
+ 主机与设备之间的数据拷贝
+ 设备内部、设备之间的拷贝

多流流水线的思路就是把一个大任务拆成"拷贝一段、算一段、回写一段"，让不同段落在不同 stream 上同时发生：拷贝走 PCIe，计算走 SM，两者的硬件资源不冲突，理论上可以完全重叠。实际能重叠多少取决于搬运量和计算量的比值，下一节会量一遍。

默认流（legacy default stream）是个历史包袱：没有显式指定 stream 的操作都进默认流，而默认流与 **所有其他流** 之间都有隐式同步——其他流的活干完它才开始，它没结束其他流也不能开始。这直接摧毁了多流并发的意义。CUDA 7 之后可以选择每个主机线程一个独立默认流：

#. 编译选项

   .. code-block:: bash

       nvcc --default-stream per-thread ...

#. 在 include CUDA 头文件之前定义宏

   .. code-block:: c++

       #define CUDA_API_PER_THREAD_DEFAULT_STREAM
       #include <cuda_runtime.h>

创建流时加 ``cudaStreamNonBlocking`` 也能让这条流不与 legacy 默认流同步。写库代码时这条尤其重要：你的内部流不该被使用者的默认流拦住。

.. admonition:: 默认流这个坑是怎么来的
   :class: aside

   最早的 CUDA 没有流的概念，所有操作排在一个队列里，次序就是代码次序。引入 stream 之后，为了不打破这个直觉，默认流被定义成"与所有其他流隐式同步"：它像一根横杆，别的流要等它，它也要等别的流。只用一个流的年代这毫无问题，一旦有人开始做多流流水线就立刻变成陷阱——四条流跑得好好的，中间插一次不带 stream 参数的 ``cudaMemcpy`` ，并发就没了。

   CUDA 7（2015 年）给了两条出路：编译时加 ``--default-stream per-thread`` ，让每个主机线程拥有自己的默认流；或者在创建流时加 ``cudaStreamNonBlocking`` ，声明这条流不与 legacy 默认流同步。前者改全局行为，适合应用；后者改单条流，适合库。

   所以本节开头那句"看起来同步、实际异步"，真正麻烦的从来不是异步，而是默认语义为了兼容旧代码背上的历史包袱。

event：计时与跨流依赖
------------------------

CUDA event 有两个用途：记录时间点（计时），以及作为流之间的顺序信号（同步）。它记录在 stream 上，属于异步操作，必须等事件完成才能读时间。``examples/03_event_timing.cu`` 是计时的标准写法——先预热一次，再循环 20 次取平均：

.. literalinclude:: ../examples/03_event_timing.cu
   :language: cuda
   :start-at: cudaEvent_t start;
   :end-before: CUDA_CHECK(cudaFree(d_x));

三个容易错的细节：不预热会算进首次 launch 和缓存未命中的开销；短 kernel 必须循环多次取平均，单次事件的精度不够；``cudaEventSynchronize`` 之后再 ``cudaEventElapsedTime`` ，顺序反了读到的是未完成的时间戳。

异步的意义在于 **不要用整设备同步来建立顺序**。``examples/21_stream_priority.cu`` 的第一部分让 ``produce`` 跑在 ``s1`` 、``check`` 跑在 ``s2`` ，两者之间只用 event 传递顺序：

.. literalinclude:: ../examples/21_stream_priority.cu
   :language: cuda
   :start-at: // 1. 跨流 event 依赖
   :end-before: // 2. 流优先级

要点：

+ ``cudaEventRecord(ready, s1)`` 把事件插在 ``s1`` 队列中当前位置，表示"这之前的活都干完了"
+ ``cudaStreamWaitEvent(s2, ready, 0)`` 让 ``s2`` 在这里等，但 **不阻塞主机** ——主机可以继续往 ``s2`` 或别的流提交
+ 只用来传递顺序的 event 用 ``cudaEventDisableTiming`` 创建，比带计时的 event 轻量

这就把"数据依赖"表达成了流之间的偏序，而不是"整个设备停下来"。

流优先级
------------

优先级要解决的问题很具体：同一张卡上既有"必须在 20 ms 内出结果"的任务，又有"跑完就行"的批处理任务，后者把 SM 占满之后，前者的延迟会从几十微秒涨到几百毫秒。现象是交互式预览或在线推理的首帧时间，随后台任务量线性变差。

机制在硬件调度这一层，而且只作用于一个时刻：**某个 block 结束、SM 出现空槽、前端要挑下一个 block 的时候** 。GPU 前端从各条流的硬件队列里取 block 分给空闲 SM，优先级改变的是"先看哪条队列"。两个推论直接决定了它能不能帮上忙：

+ 已经发出去的 block 不会被抢占，优先级挤不开正在跑的活。所以它生效的前提是低优先级流还有大量 **没发出去** 的 block，也就是它的 block 数远大于同时驻留数
+ 它不改变任何单个 block 或单个 kernel 的执行速度。省下的是排队时间，不是计算时间

``examples/21_stream_priority.cu`` 就是这个前提的实测。两个 kernel 的工作量与数据完全无关，同样做 4000 次乘加，唯一的区别是提交到哪条流上：

.. literalinclude:: ../examples/21_stream_priority.cu
   :language: cuda
   :start-at: // 每个线程做固定次数的浮点运算
   :end-before: // 跨流依赖：本 kernel 读到的必须是上游 kernel 写好的数据

第二部分先让低优先级流把 GPU 占满（grid 开到 SM 数的 8 倍），再提交同样工作量的高优先级流：

.. literalinclude:: ../examples/21_stream_priority.cu
   :language: cuda
   :start-at: // 2. 流优先级
   :end-before: float sum = 0.0f;

本机（RTX 4060 Laptop，优先级范围 ``-5..0`` ，数值越小优先级越高）实测：低优先级流 0.608 ms，高优先级流 0.453 ms。两者工作量相同，差距约 25%，全部来自"抢空槽位的次序"——高优先级流的 block 从第一个空槽开始就优先拿到位置，于是它的 8 个 kernel 一路往前插队。要注意这个数是有条件才成立的，引用时必须带上"低优先级先占满、grid = SM × 8"这两个前提；把高优先级流换成只有几个 block 的小 kernel，或者反过来让高优先级流先提交，就测不出这个差距。

判断这条优化对自己有没有用，先量三样：

+ **优先级范围** ：``cudaDeviceGetStreamPriorityRange`` 。有的卡只有 ``-1..0`` 两档，有的会返回 ``0..0`` （等于不支持），这时这段代码完全不起作用
+ **block 数与驻留数的比值** ：``gridDim`` 要明显大于"SM 数 × 每 SM 驻留 block 数"（本机约 24 × 6 = 144），否则一次就发完了，没有空槽可抢。示例取 SM × 8 正是为了制造空槽
+ **两条流的完成时间差** ：差距接近 0 说明空槽出现得太稀，或者低优先级任务都是长寿 block。差距远大于预期则要警惕另一端——低优先级流被压得太狠，批处理任务的完成时间被拉长；优先级只该调整次序，不该让一边几乎推不动

还有一层常见的空转：以为把优先级数值调到最高就会更快。两条流之间，``-5`` 与 ``-1`` 的效果完全相同，差别只在相对次序；三条以上才有中间档的意义。它能改变的只有排队位置，改动不了 GPU 上同时驻留多少 block。

.. warning::

   优先级是 **调度偏好，不是保证**。它只影响"下一个空出来的 SM 槽位给谁"，不保证顺序、不保证抢占已在执行的 block、也不保证高优先级流一定先结束。示例里校验的也只是"结果有效"，而不是"谁先完成"——把优先级当同步原语用，程序会在负载变化时随机出错。

真正需要优先级的场景是"有实时性要求的任务和批处理任务共用一张卡"，而不是"想让自己这条流快一点"。单条流内部没有可竞争的对手。

如果需要的不是"偏好"而是"保证"，优先级不够用，得换隔离手段：把两类任务分到不同的卡、用 MPS 或 MIG 做硬件分区、或者让低优先级任务在主机侧自己限流（控制它在飞的流数与提交节奏，见本章「主机侧并发」）。优先级能做的只是把排队位置前移，做不到"这张卡上只跑我"。

多流流水线：能拿到多少
--------------------------

``examples/04_streams_pipeline.cu`` 把 16 MB（4M 个 float）分成 4 块，每块在自己的流上做 H2D → kernel → D2H，然后和"单流顺序处理"对比：

.. literalinclude:: ../examples/04_streams_pipeline.cu
   :language: cuda
   :start-at: // 每个流负责一块数据
   :end-before: // 计时：单流顺序处理 vs 4 流流水线

本机实测（GPU 空闲时，多次运行取典型值）：

.. list-table::
   :header-rows: 1

   * - 方式
     - 耗时
     - 相对加速
   * - 单流顺序处理
     - 约 2.9 ms
     - 1.00x
   * - 4 流流水线
     - 约 2.1 ms
     - 1.3 ~ 1.4x

只有 1.3 倍，而不是教科书上常说的"接近 2 倍"，原因必须说清楚，否则会误判这类优化的收益：

+ **kernel 本身太短**。每块 4 MB 数据、kernel 只做一次乘加，执行约 0.05 ms；而一次 4 MB 的 PCIe 拷贝要 0.3 ms 量级。流水线能重叠的是"拷贝与计算"，可计算这边只占 15%，重叠的上限就摆在那里
+ **PCIe 带宽是条硬上限**。总量 32 MB 的搬运，无论分几个流都要走同一条总线，实测下界约 2.0 ms。分块只能让 kernel 藏进拷贝里，不能让拷贝变快
+ 单流时 H2D、kernel、D2H 严格串行；多流时第 i 块的 D2H 可以和第 i+1 块的 H2D 同时进行（PCIe 上下行独立），这部分才是实测收益的主要来源

想把收益做大，方向是提高"计算/搬运"的比值，而不是继续加流：

+ 增大每块的 kernel 工作量（同一份数据多做几遍运算，或用更大的数据块）
+ 减少搬运量（数据在显存里多留几轮、把多次 kernel 合成一次）
+ 检查主机缓冲是否真的锁页（见 :doc:`memory_management` ），pageable 内存上这些重叠全都不存在
+ 流数不必多：本机 4 条足够，超过"能同时驻留的拷贝数 + SM 饱和数"之后只会增加调度开销

用 ``nsys`` 看时间线是验证重叠有没有发生的唯一可靠办法：如果 4 条流的拷贝段在时间线上严丝合缝地首尾相接、没有交叠，说明重叠根本没发生（常见原因是用了 pageable 内存或 legacy 默认流）。

.. admonition:: 转码服务里的天然流水线
   :class: aside

   视频转码是把多流流水线用得最彻底的一类工程。解码、像素处理与编码分别落在不同的硬件单元上：NVDEC 负责解码，缩放与滤波是 SM 上的 kernel，NVENC 负责编码。三者的资源互不争抢，天然就是三段可以首尾交叠的活——一路视频里，第 i 帧在编码时第 i+1 帧可以同时在解码；多路视频之间，每路一条流。

   这也说明本节那句"提高计算与搬运的比值"为什么值得记住：转码服务里如果搬运占了七成时间，再加流也只能拿到那个上限，真正有效的做法是让解码后的帧留在显存里，整条链路不出显存。

   同一套思路后来被搬到推理服务上：预处理、推理、后处理各占一条流，用 event 连成偏序，再把整段序列录成 graph 重放。下一节讲的就是这个。

CUDA Graph
--------------

一次 kernel launch 的主机侧提交开销约 1.2 ~ 1.5 µs，与 kernel 干多少活无关（见 :doc:`performance` 的 kernel launch 开销一节）。当一段固定序列要重复成千上万次时，这笔开销会累积成主要成本。CUDA Graph 的思路是：把整段序列录成一张图，之后每次只提交 **一个** graph launch。

``examples/17_cuda_graph.cu`` 用 8 个 stage 的序列对比逐个 launch 与 graph 重放，并逐元素校验两者结果完全一致：

.. literalinclude:: ../examples/17_cuda_graph.cu
   :language: cuda
   :start-at: // 图方式：录制一次序列
   :end-before: double time_ms(

这里的录制方式叫 **stream capture** ：在 ``cudaStreamBeginCapture`` 和 ``cudaStreamEndCapture`` 之间正常写 CUDA 调用，驱动把它们记录下来而不是真的执行，得到一个 ``cudaGraph_t`` ；``cudaGraphInstantiate`` 把它编译成可执行的 ``cudaGraphExec_t`` 。另一种方式是逐个 ``cudaGraphAddKernelNode`` 手工建图，节点多的时候非常啰嗦，只在需要动态改图时才用。

本机实测（8 stage × 200 轮）：逐个 launch 5.572 ms，graph 重放 4.647 ms，约 1.20x；摊到每次 kernel launch 是 3.48 µs → 2.90 µs。加速比看起来不大，是因为示例里的 kernel 本身有活干（256K 个 float 的乘加）；换成真正的小 kernel，收益会明显得多——省下的正是那 1 µs 量级的提交开销。

.. list-table::
   :header-rows: 1

   * - 场景
     - 是否适合用 graph
   * - 固定的 kernel 序列，重复很多次（层叠推理、迭代求解）
     - 适合，收益随重复次数放大
   * - kernel 很短、launch 开销占比高
     - 最适合，这正是 graph 的主场
   * - 序列形状每次都不一样（动态控制流、变长 batch）
     - 不适合，改图比重新建图更贵
   * - 只有几次 launch
     - 不值得，建图和实例化本身要花时间

几条限制值得提前知道：

+ capture 期间 **不能调用同步 API** （``cudaDeviceSynchronize`` 、同步 ``cudaMemcpy`` 等），否则 capture 直接失败。需要拷贝的话用 ``cudaMemcpyAsync``
+ capture 期间不能用 legacy 默认流的某些模式；用显式 stream 最稳
+ 图中的 kernel 参数在 instantiate 时就固化了。指针变了要用 ``cudaGraphExecUpdate`` 或重建，不能指望它读运行时的新值
+ graph 里的节点在重放时可以并发调度（没有依赖的节点可以同时跑），所以 graph 有时会比"逐个 launch"多出一层并行收益——这也是为什么实测加速比不完全等于"省下的提交开销"
+ 调试期先不用 graph：时间线上看不出每个节点的名字，``ncu`` 分析也麻烦。先用普通写法把性能调好，最后再把固定序列包进 graph

.. admonition:: 为几千个 5 微秒的 kernel 而生
   :class: aside

   CUDA Graph 的动机非常具体：深度学习推理把一个网络切成几百上千个小算子，每个算子单独 launch、每个只要几微秒，主机侧提交开销反而成了瓶颈。GPU 很快、CPU 喂不饱它，这个现象在 2017 年前后随着模型变深变得明显，工程上叫 launch-bound。

   最早绕过去的是 TensorRT：它在内部把整个网络当成一张可重放的执行图，一次提交跑完一轮，用户看不到中间那些 launch。CUDA 10（2018 年）把这套做法提炼成 Runtime API，也就是 ``cudaStreamBeginCapture`` 与 ``cudaGraphInstantiate`` 这一组；此后几年它从"推理专用技巧"变成了训练、求解器、数据处理都在用的常规手段。

   放回本节就很好理解：graph 省的不是 GPU 的时间，而是 CPU 的提交次数。所以判断要不要用它，只需问一句"这段序列的 kernel 有多小、要重复多少遍"。

主机侧并发
--------------

GPU 侧的并发靠 stream，主机侧的并发靠线程，两者配合时的坑几乎都出在同一个误解上：把 stream 当成一个线程安全的容器。典型现象是这样的——四个工作线程各自往同一条 stream 上提交 kernel，单看每个 kernel 都正常，总时间却比单线程提交还长，而且偶尔算错。原因在于同一条 stream 内的顺序由驱动侧的锁竞争决定，而不是你代码里的调用顺序。

三层的责任要分开看：

+ **主机线程模型** ：一条 stream 就是一个队列，多个线程往里塞命令是合法的，"谁先谁后"却变成不确定。跨线程共享 stream 时，正确性只能靠你自己串行化，或者改成每个线程一条流
+ **驱动** ：每次入队都要拿一次上下文相关的锁，多个线程同时提交就会在锁上互相等。所以"多线程提交"不等于"多倍的提交吞吐"；kernel 只有几微秒时尤其明显，那本来就是主机侧受限的场景，线程一多反而在锁上排队
+ **运行时** ：``--default-stream per-thread`` 让每个主机线程拥有自己的默认流，两个线程的 ``<<<>>>`` 才会真正并行入队。不开这个选项时，所有线程共用同一条 legacy 默认流，而它与所有流隐式同步（见本章开头的隐式同步点表），并行直接消失

要不要多线程，先量一个数：主机侧"准备一轮数据 + 提交"的时间，和 GPU 跑一轮的时间谁长。前者明显更短时，一个线程就足够喂饱多条流——``examples/04_streams_pipeline.cu`` 就是单个线程顺序提交 4 条流上的 H2D / kernel / D2H，重叠照样发生。只有主机侧自己就很慢（解码、压缩、生成随机数、读文件）时，多线程才有意义，因为那时 CPU 才是瓶颈。

反过来，多开线程也突破不了总线。那张卡上 32 MB 的搬运下界约 2.0 ms，四个线程一起提交走的还是同一条 PCIe，重叠的上限由总线决定，与线程数无关。这和本章「多流流水线」一节的 1.3 倍是同一笔账：以为多开几个主机线程就能把 1.3 推到 2 倍，是这类优化里最常见的空想。

具体写法上，每个工作线程独占自己的流和显存缓冲，是唯一不需要额外加锁的模式：

.. code-block:: cuda

    // 示意：每个工作线程独占一条流。示例目录里没有对应文件
    void worker(const float* h_in, size_t n) {
        cudaStream_t s = nullptr;
        // NonBlocking：不与 legacy 默认流隐式同步，库代码里必须加
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);

        float* d = nullptr;
        cudaMalloc(&d, n * sizeof(float));   // 注意：这一步会把并发还回去
        cudaMemcpyAsync(d, h_in, n * sizeof(float), cudaMemcpyHostToDevice, s);
        kernel<<<grid, block, 0, s>>>(d);
        cudaStreamSynchronize(s);            // 只等自己这条流
        cudaFree(d);
        cudaStreamDestroy(s);
    }

这段示意里有两处会让并发悄悄退回串行。一是 ``cudaMalloc`` / ``cudaFree`` ：传统实现要做设备级同步，等于每个线程都在等所有人，热循环里应当换成内存池（见 :doc:`memory_management` 的 ``cudaMallocAsync`` 一节）。二是 ``h_in`` 必须是锁页内存，普通 ``std::vector`` 上的 ``cudaMemcpyAsync`` 会退化成同步拷贝，异步语义当场消失（见本章「异步是从哪里开始失效的」）。

几条更细的经验，每条都对应一次具体的失败：

+ **一个主机线程管一条（或一组）stream** 。多个线程同时往同一条 stream 提交虽然合法，但顺序不确定，几乎总是 bug
+ 等待 GPU 时用 ``cudaStreamSynchronize`` / ``cudaEventSynchronize`` ，不要轮询 ``cudaStreamQuery`` 。轮询会占满一个 CPU 核，现象是"程序吃满一个核但 GPU 利用率不高"；阻塞等待会主动让出 CPU，同机的其他线程才有机会跑
+ 想让阻塞等待不白占 CPU 功耗，可以 ``cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)`` ，让等待走中断而不是忙等；代价是唤醒延迟略高（几十微秒量级），对"每轮只有几微秒 kernel"的循环并不划算
+ 需要在 stream 中间插入主机回调（比如进度上报）时用 ``cudaLaunchHostFunc`` 。回调运行在驱动的工作线程上，里面 **不能调用任何 CUDA API** ——只要有一个调用会同步设备，它就在等一个永远不会完成的自己，直接死锁

排错顺序
------------

异步程序的 bug 只有两类表现，但两类要查的东西几乎不重叠，顺序搞反等于白跑一轮：

+ **结果偶尔不对** ：先怀疑并发，后怀疑算法。典型现象是同一份输入跑十次错一次，或者错误总是落在最后几个元素上（越界与漏同步最容易出现在边界）。这类问题不能靠"多跑几次都对了"排除——竞争在 GPU 上本来就可能几千次才命中一次
+ **性能完全没提升** ：先怀疑同步与内存，后怀疑 kernel。典型现象是时间线上拷贝段和 kernel 段首尾相接、没有交叠，或者主机侧有一大段空白；这两件事在 kernel 代码里一个字都看不出来

顺序之所以不能反，是因为这两类工具都会改变程序的时序。memcheck 让 kernel 慢几十倍，原本被时间掩盖的竞争会浮出来；ncu 干脆把同一个 kernel 重放多次，"偶发"因此变成"必现"。反过来，在一个还会算错的程序上做性能分析也没有意义——你测到的耗时可能来自根本没算完的工作。所以遇到"又慢又不对"，一律先按第一类走。

先照症状查一次表，能省掉一半的来回：

.. list-table::
   :header-rows: 1

   * - 症状
     - 第一个动作
     - 最可能的机制
   * - 结果每次不同，规模越大越容易错
     - 降到单流、每个 kernel 之间加整设备同步，再复现
     - 跨流缺 event 依赖，读到了上一轮的数据
   * - 错误集中在最后几个元素
     - ``compute-sanitizer --tool memcheck``
     - 边界越界，或最后一轮分块漏了 ``__syncthreads()``
   * - 结果只差在末位
     - 与 CPU 串行版本比误差范围
     - 归约换顺序、``atomicAdd`` 浮点累加的舍入差异，不是 bug
   * - 多流完全没加速
     - ``nsys`` 看拷贝段之间有没有交叠
     - 主机缓冲是 pageable 内存，或用了 legacy 默认流
   * - 加了流反而更慢
     - ``nsys`` 量 kernel 之间的空隙宽度
     - 提交间隙与调度开销盖过了重叠收益
   * - 首次调用慢、之后正常
     - 预热一次再计时
     - 模块加载与缓存未命中，属于计时方法问题

第一类（正确性）的顺序：

#. 把并发降到最小。所有 kernel 提交到同一条流、每步之间 ``cudaDeviceSynchronize`` 。错误消失才说明确实与并发有关；错误还在就直接跳到 :doc:`api` 的错误处理一节，按越界、未初始化、算法本身错去查
#. 并发是原因时，上 ``compute-sanitizer`` 。``--tool memcheck`` 抓越界与非法访问，``--tool racecheck`` 抓 shared memory 的访问竞争，``--tool initcheck`` 抓未初始化读
#. sanitizer 全绿但结果仍偶发错误，重点查两处：漏了同步就读回结果（``cudaMemcpyAsync`` 之后直接读主机缓冲），以及跨 stream 的 global 内存竞争。``racecheck`` 只覆盖 shared memory，跨 stream 的全局竞争它看不到，只能靠代码审查、或用 event 把依赖显式写出来
#. 最后才轮到数据本身：归约换求和顺序、``atomicAdd`` 做浮点累加，结果都会随调度顺序小幅变化。判据是"差异是否在预期精度内"，而不是"逐位相同"

还有一条只在异步程序里出现的定位难点：kernel 执行期的错误（非法访存、崩溃）不是当场返回，而是被记在上下文里，等下一次同步或下一个无关 API 才浮出来（见 :doc:`api` 的错误处理一节的粘滞错误）。多流下这个"下一次"可能等的是另一条流，报错位置与真正出错的 kernel 能差好几屏。判据是倒着找：从第一次返回错误的那次同步调用往前扫，最近一次没有紧跟同步的 kernel 就是嫌疑对象。

第一类的判据可以写得很具体：把主机侧每一个"从设备读回数据"的位置列出来（同步 ``cudaMemcpy`` 到主机、``cudaMemcpyAsync`` 之后立刻读主机缓冲、直接访问 mapped 内存），每个位置之前必须存在一次作用域覆盖全部生产者流的同步——要么 ``cudaStreamSynchronize`` 把所有相关流等齐，要么用 event 建立了偏序。没有这个条件的读取点就是可疑点，逐个补上再看错误是否还在。跨流依赖忘写 ``cudaStreamWaitEvent`` 时，读到的往往是上一轮的值，在小数据上因为"快慢差不多"而碰巧正确，换一张卡或换一版驱动就开始出错，这也是它最难查的原因。

第二类（性能）的顺序：

#. ``nsys profile`` 看时间线。判据很直接：多流时不同流的拷贝段与 kernel 段应该在时间轴上交叠；如果它们严丝合缝地首尾相接，重叠根本没有发生
#. 重叠没发生，先查两件事：主机缓冲是不是真的锁页（pageable 内存上 ``cudaMemcpyAsync`` 退化成同步，见 :doc:`memory_management` ），以及有没有用到 legacy 默认流
#. 重叠发生了但总时间没降，说明瓶颈不在重叠上。用 ``ncu`` 量这个 kernel 的 SpeedOfLight：带宽已经打到峰值七成以上，加流只会让拷贝和计算抢同一条总线

时间线上除了重叠，还值得看两处细节：kernel 之间的空隙有多宽（每次约 1 µs 的提交间隙在几十个 kernel 的循环里会累积成可观的数字，见 :doc:`performance` 的 launch 开销一节），以及拷贝段是否与 CPU 调用严格对齐——如果每一段拷贝都和主机侧某次调用同时开始、同时结束，用的多半还是同步版拷贝。

第二步的误判在这类排查里最常见：改了写法、时间没变，于是回头改 kernel，其实瓶颈压根不在那。现成的例子是 ``examples/13_grid_stride.cu`` ——把 grid 从 65536（一次性覆盖）改成 144（刚好等于驻留 block 数）再套上 grid-stride，实测 197 GB/s 与 201 GB/s，几乎持平；``float4`` 向量化只多 3%。这两次"以为会变快"都发生在带宽已经打到峰值七成的时候，收益空间本来就只有几个百分点。

.. warning::

   不要在 sanitizer 里查性能。memcheck 与 racecheck 都靠插桩工作，程序会慢几个数量级，那个时间只反映插桩开销。正确性问题用 sanitizer 收尾，性能问题交给 ``nsys`` / ``ncu`` （见 :doc:`performance` 的性能分析工具一节）。

.. seealso::

   + 事件计时的其他注意事项与 profiler 用法见 :doc:`performance`
   + pin 内存、统一内存与内存池见 :doc:`memory_management`
   + 官方导览：`GPU Pro Tip: CUDA 7 Streams Simplify Concurrency <https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/>`_
   + CUDA Graph 的官方说明：`Getting Started with CUDA Graphs <https://developer.nvidia.com/blog/cuda-graphs/>`_
   + 多卡场景下的跨设备 event 与 NCCL 用法见 :doc:`multi_gpu`
