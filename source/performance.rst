性能优化与分析
====================

性能优化的通用流程
----------------------------------------

性能优化的通用流程是：先保证结果正确（可用 ``compute-sanitizer`` 检查越界和竞态），再通过计时和 profiler 找到瓶颈，针对瓶颈做单项改动，最后用同样的方法验证收益，避免凭感觉优化。

程序耗时统计
----------------------------------------

kernel launch 本身是异步的，直接在主线程里用 ``std::chrono`` 包住 launch 只能测到 CPU 提交任务的时间。常用的 GPU 计时方式有两种：

+ 在 GPU 任务前后插入 ``cudaDeviceSynchronize()`` 或 ``cudaStreamSynchronize()``，再在主机侧计时（简单，但会引入同步开销）
+ 使用 CUDA event 记录在 stream 上，再用 ``cudaEventElapsedTime`` 读取时间（推荐，精度更高且支持异步流）

使用 event 计时的典型写法：

.. code-block:: cuda

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    kernel<<<grid, block>>>(...);          // 预热一次
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        kernel<<<grid, block>>>(...);
    }
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);            // 必须等事件完成
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    // 平均耗时 = ms / iters

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

注意事项：

+ 计时前先预热，避免首次 launch、模块加载和缓存未命中的影响
+ 短 kernel 单次计时误差较大，通常循环多次取平均值
+ ``cudaEventElapsedTime`` 的分辨率约为 0.5 微秒，极短 kernel 需要多次累加测量
+ 完整示例见 ``examples/03_event_timing.cu``

kernel launch 开销
----------------------------------------

一次 launch 不只是"启动一个 kernel"：主机要把参数打包成命令写进队列，驱动再交给 GPU 前端调度。这项开销和 kernel 干多少活无关，所以 kernel 越短它占比越高，也是理解 grid-stride、单段式归约、CUDA Graph 的前提。

``examples/16_launch_overhead.cu`` 分别测了"主机提交耗时"（只统计入队，不同步）和"连续 launch 的平均耗时"（event 包住整批 launch）：

.. list-table::
   :header-rows: 1

   * - 场景
     - 主机提交
     - 连续 launch
   * - 空 kernel（1 block × 1 thread）
     - 1.19 µs
     - 1.16 µs
   * - 单 block 小 kernel（256 thread）
     - 1.43 µs
     - 1.51 µs

本机是 CUDA 13.4 + 595 驱动，launch 开销在 1~1.5 µs；老一些的 Toolkit 和驱动上常见 5~10 µs，所以引用别人的数字时要带上环境，否则会高估这项优化的收益。

真正吃开销的是 **launch 次数**。同样是 4096 个 block 的工作量：

+ 拆成 4096 次 launch：5.902 ms
+ 合并成 1 次 launch：0.005 ms

差了三个数量级（1167x）。这 5.9 ms 里几乎全是 1.4 µs × 4096 的纯提交开销，真正干活只要几微秒。``13_grid_stride`` （见 :doc:`examples` ）用 grid-stride、``14_memory_fence`` （见 :doc:`patterns` ）用单段式归约，本质都是把"多次 launch"压成"一次 launch"；序列本身固定、无法合并时，则用 CUDA Graph 把 N 次提交压成 1 次（见 :doc:`async` 的 CUDA Graph 一节）。

.. tip::

   要不要为减少 launch 次数动手，先做个估算：单次 kernel 执行时间 × 次数 与 次数 × launch 开销 谁大。单次只有几微秒时，launch 开销能占一半以上；单次已经上百微秒，这项优化基本没有意义。

.. admonition:: 旁注 · 算子融合其实是在省 launch
   :class: aside

   深度学习框架里被反复讨论的"算子融合"，从 GPU 的角度看首先是一笔 launch 账：把 add、relu、mul 三个相邻的小 kernel 合成一个，省下两次提交，也省下两次把中间结果写回显存再读出来。前者就是本节这几微秒，后者往往才是更大的那一半。

   这也是融合规则总是"能不拆就不拆"的原因：GPU 算力这十年涨得比主机侧单核的提交能力快得多，一个 5 微秒的 kernel 里，SM 真正干活的时间可能只占一小部分。编译器与推理引擎做的事，本质上是把"多次 launch"重排成"少数几次大 launch"。

   顺着本节的判断方法走：先量一次 kernel 平均多久，再乘上次数看提交开销占多少。占比高才值得为融合改代码；占比低，收益会被访存和并行度掩盖。

使用shared memory
----------------------------------------

`CUDA shared memory is a type of memory accessible to all threads within the same block. It resides on the GPU chip itself, making it significantly faster to access compared to off-chip global memory.`

`Shared Memory shares on-chip storage with the L1 cache. But Shared memory is explicitly controlled by the programmer and used for inter-thread communication and data sharing, while the L1 cache is managed by the GPU hardware and helps improve memory access latency and bandwidth by caching data and instructions fetched from global memory.`

shared memory 的作用域是同一个 block，生命周期与 block 相同。使用要点：

+ 静态分配：在 kernel 内声明 ``__shared__ float tile[TILE][TILE];``
+ 动态分配：声明 ``extern __shared__ float smem[];``，启动 kernel 时在第三个参数指定字节数，如 ``kernel<<<grid, block, bytes>>>(...)``
+ 访问共享内存前必须用 ``__syncthreads()`` 保证数据写入完成；分块循环中也要在下一轮覆盖前再次同步
+ shared memory 和寄存器共同限制 occupancy，分配过多会降低 SM 上并发驻留的 block 数
+ 同一个 warp 访问不同 bank 的地址可并行完成；如果多个线程访问同一 bank 的不同地址会产生 bank conflict。对二维数组按行宽加 1 的 padding（如 ``tile[TILE][TILE + 1]``）可以打散转置等场景下的冲突

可以通过打印 ``cudaDeviceProp`` 结构体的 ``sharedMemPerBlock`` 成员来获取每个 block 可用的 shared memory 容量，如对于 NVIDIA GeForce RTX 4060 其默认大小为 48KB。较大的动态 shared memory 需要通过 ``cudaFuncSetAttribute`` 申请 opt-in。

实际效果对比示例：

+ ``examples/05_transpose.cu``：朴素转置与 shared memory 分块转置（含 padding 消除 bank conflict）的耗时对比
+ ``examples/06_matmul_tiled.cu``：shared memory 分块矩阵乘法与朴素矩阵乘法

参考：

#. https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory-8-x
#. https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/
#. https://medium.com/@fatlip/cuda-shared-memory-23cd1a0d4e39

shared memory 与 bank conflict
----------------------------------------

shared memory 被切成 32 个 bank（与 warp 大小一致），每个 bank 宽 4 字节，地址按 ``地址 / 4 % 32`` 映射到 bank。一个 warp 的 32 个 lane 如果访问落在 **同一个 bank 的不同地址** 上，硬件只能串行处理，称为 bank conflict；如果落在同一地址，则走广播，不算冲突。

最典型的冲突场景是按列访问二维数组。假定 shared memory 里有一块 ``[32][32]`` 的 tile，``STRIDE`` 是每行元素个数：

.. code-block:: cuda

    extern __shared__ float tile[];   // 大小在 launch 时给出
    // 每个 lane 读不同行的同一列，地址间隔正好是 STRIDE
    acc += tile[lane * STRIDE + col];

``STRIDE = 32`` 时 32 个 lane 的地址都是 ``lane * 32 + col``，除以 4 取模 32 后全部落在同一个 bank，形成 32 路冲突；把行宽补一列变成 ``STRIDE = 33``，bank 索引随行号轮转，冲突消失。

``examples/11_bank_conflict.cu`` 用同一个 kernel 模板只改动态 shared memory 的字节数，实测（单个 warp，4 个独立累加器）：

.. list-table::
   :header-rows: 1

   * - 行宽
     - 耗时
     - 说明
   * - ``STRIDE = 32``
     - 5 ~ 6 ms
     - 32 路冲突
   * - ``STRIDE = 33``
     - 约 0.5 ms
     - 无冲突，快约 10 倍

理论上限是 32 倍，实测稳定在 10 倍左右，差距来自指令发射和其他访存的掩盖。这个例子同时演示了动态 shared memory 的用法：内核里声明 ``extern __shared__ float tile[];`` ，启动时在第三个参数写字节数 ``kernel<<<grid, block, bytes>>>(...)``。动态分配的 shared memory 不占静态配额，但默认单个 block 上限是 48 KB，要用更多需要 ``cudaFuncSetAttribute`` 申请 opt-in（见本章「使用shared memory」一节）。

矩阵转置示例（``examples/05_transpose.cu``）用的就是同样的 padding 技巧：``tile[TILE][TILE + 1]``。

访存优化：合并、向量化与带宽上限
----------------------------------------

大部分 kernel 在优化前就已经是访存带宽受限的，这时换算法不如把访存做对。第一步是算清楚"离带宽上限还有多远"：以 ``y = a * x + y`` 为例，每个元素读 ``x`` 、读 ``y`` 、写 ``y`` ，共 12 字节访存，于是

.. code-block:: bash

    有效带宽 = 12 * n / 耗时

把这个数和 ``bandwidthTest`` 的 D2D 结果（或 ncu 的 SpeedOfLight 里 memory throughput）对比。已经达到峰值 80% 以上，说明是带宽受限，继续优化计算没有意义；只有三四成，才是访存模式有问题。

**合并访存是前提**。一个 warp 的 32 个 lane 访问连续地址时，只需要一次 128 字节的事务；如果每个 lane 的步长是 32 个元素，同样的数据量就要拆成 32 次事务，带宽利用率直接掉到 1/32。这就是为什么大多数 kernel 都应该让 ``threadIdx.x`` 对应最内层、最连续的维度。

**向量化访存是进一步的加速手段**。让每个线程一次搬运 16 字节（``float4`` / ``int4`` ），指令数降到四分之一，访存请求也更少：

.. code-block:: cuda

    __global__ void scale_vec4(float a, const float4* __restrict__ in,
                               float4* __restrict__ out, int n4) {
        const int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            float4 v = in[i];
            v.x *= a;
            v.y *= a;
            v.z *= a;
            v.w *= a;
            out[i] = v;
        }
    }

主机侧把指针重新解释即可，``cudaMalloc`` 的返回值至少 256 字节对齐，满足 16 字节的要求：

.. code-block:: cuda

    const float4* d_in4 = reinterpret_cast<const float4*>(d_in);
    scale_vec4<<<grid, block>>>(a, d_in4, d_out4, n / 4);

几个容易踩的坑：

+ ``float3`` 是 12 字节，不是 2 的幂，无法生成 16 字节的向量访存，遍历三维数据时也不连续，不要用它做向量化
+ 用 ``double2`` （16 字节）或 ``int4`` 时同样要保证对齐；对结构体数组要显式 ``alignas(16)``
+ 结构体数组（AoS）会把一个元素的多个字段打包在一起，warp 访问时步长不是 4 字节，无法合并。改成结构体数组到数组（SoA），或者干脆拆成多个数组
+ 元素总数不是 4 的整数倍时，要么单独处理尾巴，要么让 kernel 用 ``if (i < n4)`` 之外再补一个标量循环

三段式优化在同一份数据上的效果可以直接跑出来：

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

``examples/13_grid_stride.cu`` 对比一次性覆盖、grid-stride、grid-stride + ``float4`` 三种写法，并打印各自的 GB/s。RTX 4060 Laptop 上 16M 元素的实测约为 197 / 201 / 206 GB/s：前两者基本持平（带宽已经用满，grid 开多大并不影响结果），``float4`` 只多出 3% 左右。三者都只有 272 GB/s 峰值的七成多，瓶颈在带宽本身而不是指令数；如果连三四成都不到，问题多半在并行度不足或访存不合并，而不是缺向量化。

.. tip::

   向量化不改变访存总量，只是减少指令数、提高单次请求的字节数。如果 kernel 本来就被显存带宽卡住，它最多帮你把那几个百分点补齐；真正要提带宽，只能减少访存（复用、压缩、走 shared memory），或者换更快的存储层次。

Roofline：先判断计算受限还是带宽受限
----------------------------------------

前面两节讲了"离带宽上限还有多远"和"怎么把访存做对"，但没回答更前置的问题：**这个 kernel 到底该往哪个方向优化**。Roofline 模型给了一个可直接算的判据，它只需要一个量——算术强度（arithmetic intensity，AI）：

::

    AI          = FLOPs / 传输字节数
    AI(拐点)    = 峰值 FLOPS / 峰值带宽

AI 低于拐点的 kernel 受带宽限制，再优化计算也不会更快；高于拐点才有可能是计算受限。

以本机 RTX 4060 Laptop 为例：显存带宽峰值 272 GB/s，FP32 峰值按 24 个 SM × 128 lane × 2（FMA）× 实测运行时钟 2.1 GHz 估算约 12.9 TFLOPS，于是拐点约为 47 FLOP/Byte。

把两个现成示例落到这张图上：

.. list-table::
   :header-rows: 1

   * - kernel
     - FLOPs
     - 最少访存
     - AI
     - 实测
     - 峰值占比
     - 判定
   * - ``13_grid_stride`` / saxpy
     - 2 × n
     - 12 × n 字节
     - 0.17
     - 197 GB/s
     - 带宽 72%
     - 带宽受限
   * - ``06_matmul_tiled`` / 512³
     - 2 × 512³
     - 3 × 512² × 4 字节
     - 85
     - 1.01 TFLOPS
     - 计算 7.8%
     - 两头都没到

第一行是标准答案：AI 远在拐点左侧，实测已经打到带宽的 72%，所以换写法只能在几个百分点上打转（见本章访存优化一节）。

第二行更值得琢磨：AI 已经过拐点，理论上归入计算受限，但实测只到计算峰值的 7.8%，带宽也远没跑满。这说明瓶颈既不是带宽也不是峰值算力，而是**延迟隐藏和指令效率**——512³ 的矩阵太小，每个 block 只有十几次分块迭代，相当一部分时间花在启动、加载 fragment 和 ``__syncthreads()`` 上。这种"两头都不挨着"的情况 Roofline 判断不出来，要靠 ``ncu`` 看 stall reasons 与 occupancy。

.. tip::

   Roofline 的正确用法是排除法：AI 远小于拐点 → 别再优化计算；AI 远大于拐点且实测接近峰值 → 已经到位；两头都不挨着 → 问题在并行度、延迟隐藏或访存模式。表中的"最少访存"指算法理论上必须搬运的字节数，实际流量通常更大（重复读、cache 行填充），所以真实 AI 往往比算出的小。

.. admonition:: 旁注 · 一张纸上的性能模型
   :class: aside

   Roofline 出自伯克利的一篇 2009 年论文，作者是 Samuel Williams、Andrew Waterman 与 David Patterson，题目就叫 "Roofline: An Insightful Visual Performance Model for Multicore Architectures"。它想回答的问题很朴素：在争论"这个核跑得够不够快"之前，先得知道上限在哪，而这个上限不该依赖任何一次具体测量。

   论文的画法就是本节那两条线：横轴算术强度取对数，纵轴性能取对数，带宽斜线与算力平顶围出一个屋顶，任何 kernel 都只能待在屋顶之下。它流行的原因是把"为什么优化没用"变成了一个可以算出来的坐标，而不必靠经验争论。

   后来这张图常被用来论证专用加速器的必要性，也从 CPU 一路用到了 GPU。放回本章，它只是把前面几节的判断统一成了一个式子：先定位，再动手。

性能分析工具:nsys 与 ncu
----------------------------------------

``nvprof`` 已经废弃，新版本 CUDA 使用 ``nsys`` （Nsight Systems）和 ``ncu`` （Nsight Compute）分别做系统级时间线分析和单个 kernel 的深入分析。

**nsys：看时间线和整体开销**

.. code-block:: bash

    # 采集 CUDA API、kernel 和 NVTX 标记的时间线
    nsys profile --trace=cuda,nvtx,osrt -o profile ./app

    # 命令行查看统计信息
    nsys stats profile.nsys-rep

    # 用图形界面打开（可看到流并发、拷贝与计算重叠、CPU/GPU 间隙）
    nsys-ui profile.nsys-rep

然后在报告中检查 kernel 与 memcpy 是否重叠、是否存在过多的同步等待或 H2D/D2H 拷贝、CPU 侧是否有明显的提交间隙。

**ncu：看单个 kernel 的瓶颈**

.. code-block:: bash

    # 采集完整报告（SpeedOfLight、MemoryWorkloadAnalysis、Occupancy 等 section）
    ncu --set full -o report ./app

    # 只分析指定 kernel 的一次 launch
    ncu --kernel-name regex:matmul --launch-count 1 ./app

    # 直接查看关键指标
    ncu --metrics \
      sm__throughput.avg.pct_of_peak_sustained_elapsed,\
      gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
      sm__warps_active.avg.pct_of_peak_sustained_active \
      ./app

常用分析思路：

+ 先看 **SpeedOfLight**：计算吞吐和显存吞吐哪个接近上限
+ 计算受限时看指令混合、warp 停顿原因（stall reasons）和 Tensor Core 利用率
+ 访存受限时看 **MemoryWorkloadAnalysis**：全局访存是否合并、L1/L2 命中率和 bank conflict
+ 看 **Occupancy** 与资源限制（寄存器、shared memory、block 数），判断是否因资源占用过高导致延迟隐藏不足
+ ncu 需要重放 kernel，不适合直接分析超长 kernel 或交互式程序；可以先用 ``--launch-skip``、``--launch-count`` 缩小范围

.. admonition:: 旁注 · 一个工具拆成两个
   :class: aside

   ``nvprof`` 从 CUDA 3 时代就开始服役，一条命令能同时给出 API 耗时、kernel 时间和若干硬件计数器，很多老教程里的数字都是它测的。规模变大之后它的局限暴露出来：系统级时间线与单个 kernel 的深度分析，采样方式、开销、要回答的问题都不一样，挤在一个工具里两头都做不深。

   CUDA 10（2018 年）起 ``nvprof`` 与旧的 Visual Profiler 被标记为废弃，CUDA 11 起彻底移除。接替它的是两个工具：Nsight Systems 管时间线，回答"谁在等谁"；Nsight Compute 管单个 kernel，回答"这个 kernel 卡在哪"。本节的分工就是从这次拆分来的。

   顺带提醒一句：本章每个实测数字都该带上 Toolkit 与驱动版本，因为换一代工具、换一代驱动，同一段代码的计时都会变。工具换代这件事本身就说明，性能数字从来不是脱离环境的事实。

参考：

#. https://docs.nvidia.com/nsight-systems/UserGuide/
#. https://docs.nvidia.com/nsight-compute/ProfilingGuide/#
#. https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
