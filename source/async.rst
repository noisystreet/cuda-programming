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

.. admonition:: 旁注 · 默认流这个坑是怎么来的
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

当多条流抢同一批 SM 时，可以用优先级影响调度顺序。``examples/21_stream_priority.cu`` 的第二部分先让低优先级流把 GPU 占满，再提交同样工作量的高优先级流：

.. literalinclude:: ../examples/21_stream_priority.cu
   :language: cuda
   :start-at: // 2. 流优先级
   :end-before: float sum = 0.0f;

本机（RTX 4060 Laptop，优先级范围 ``-5..0`` ，数值越小优先级越高）实测：低优先级流 0.608 ms，高优先级流 0.453 ms。高优先级流在低优先级流占满 GPU 的情况下仍然先完成，差距约 25%。

.. warning::

   优先级是 **调度偏好，不是保证**。它只影响"下一个空出来的 SM 槽位给谁"，不保证顺序、不保证抢占已在执行的 block、也不保证高优先级流一定先结束。示例里校验的也只是"结果有效"，而不是"谁先完成"——把优先级当同步原语用，程序会在负载变化时随机出错。

真正需要优先级的场景是"有实时性要求的任务和批处理任务共用一张卡"，而不是"想让自己这条流快一点"。单条流内部没有可竞争的对手。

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

.. admonition:: 旁注 · 转码服务里的天然流水线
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

.. admonition:: 旁注 · 为几千个 5 微秒的 kernel 而生
   :class: aside

   CUDA Graph 的动机非常具体：深度学习推理把一个网络切成几百上千个小算子，每个算子单独 launch、每个只要几微秒，主机侧提交开销反而成了瓶颈。GPU 很快、CPU 喂不饱它，这个现象在 2017 年前后随着模型变深变得明显，工程上叫 launch-bound。

   最早绕过去的是 TensorRT：它在内部把整个网络当成一张可重放的执行图，一次提交跑完一轮，用户看不到中间那些 launch。CUDA 10（2018 年）把这套做法提炼成 Runtime API，也就是 ``cudaStreamBeginCapture`` 与 ``cudaGraphInstantiate`` 这一组；此后几年它从"推理专用技巧"变成了训练、求解器、数据处理都在用的常规手段。

   放回本节就很好理解：graph 省的不是 GPU 的时间，而是 CPU 的提交次数。所以判断要不要用它，只需问一句"这段序列的 kernel 有多小、要重复多少遍"。

主机侧并发
--------------

GPU 侧的并发靠 stream，主机侧的并发靠线程。两者配合时有几条经验：

+ **一个主机线程管一条（或一组）stream**。多个线程同时往同一条 stream 提交是合法的，但顺序不确定，几乎总是 bug
+ 想让不同线程的默认流互不影响，要么用 ``--default-stream per-thread`` ，要么每处都显式创建流
+ 等待 GPU 时用 ``cudaStreamSynchronize`` / ``cudaEventSynchronize`` 而不是轮询 ``cudaStreamQuery`` 。轮询会占满一个 CPU 核，而阻塞等待可以让出 CPU
+ 想让阻塞等待不白占 CPU 功耗，可以 ``cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)`` ，让等待走中断而不是忙等；代价是唤醒延迟略高
+ 需要在 stream 中间插入主机回调（比如进度上报）时用 ``cudaLaunchHostFunc`` ，注意回调里 **不能调用任何 CUDA API** ，否则会死锁

排错顺序
------------

异步程序的 bug 往往表现为"结果偶尔不对"或"性能完全没提升"这两类，排查顺序不一样：

+ 结果不对：先用 ``compute-sanitizer`` 跑一遍（见 :doc:`api` 的错误处理一节），它能抓到跨流的数据竞争和越界；再检查有没有漏掉 ``cudaStreamSynchronize`` 就读结果
+ 性能没提升：先用 ``nsys profile`` 看时间线，确认拷贝和 kernel 是否真的在时间上重叠。时间线上画成锯齿状的串行段，说明重叠没发生，先回头查内存是否锁页、是否用了默认流

.. seealso::

   + 事件计时的其他注意事项与 profiler 用法见 :doc:`performance`
   + pin 内存、统一内存与内存池见 :doc:`memory_management`
   + 官方导览：`GPU Pro Tip: CUDA 7 Streams Simplify Concurrency <https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/>`_
   + CUDA Graph 的官方说明：`Getting Started with CUDA Graphs <https://developer.nvidia.com/blog/cuda-graphs/>`_
   + 多卡场景下的跨设备 event 与 NCCL 用法见 :doc:`multi_gpu`
