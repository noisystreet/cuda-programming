性能优化与分析
====================

性能优化的通用流程
----------------------------------------

没有流程的优化有一个很好认的症状：改完之后确实快了，但说不清是哪一处改动的功劳，下次遇到新 kernel 只能从头再试一遍。更麻烦的一种是快了却错了——把顺序求和改成树形归约、把最后一步改成 ``atomicAdd`` 累加、或者把两段 kernel 合成一段，浮点加法的结合顺序就变了，小数据上完全看不出来，等规模上去才变成对不上的校验或偶发的错值。这两类问题来自同一个缺失：既没有基线，也不是单点改动。

所以流程固定成四步，每一步都必须拿到上一步的数字才往下走。

**第一步：先让结果对，并把"对"写成会自动失败的检查** 。越界与竞态先用 ``compute-sanitizer`` 过一遍（见 :doc:`api` 的错误处理一节），再把结果校验写成"不通过就返回非零"的断言，而不是打印两行数靠眼睛看。性能章节经常跳过这一步，代价是后面每次优化都多一层不确定：慢了 3% 时你无法判断是改动的问题，还是上次埋下的错值让 kernel 提前退出、少干了活。

**第二步：建立可复现的基线** 。基线要固定三件事：数据规模、运行环境（Toolkit 与驱动版本）、计时方式。本章每个数字都带环境，道理就在这里——``examples/16_launch_overhead.cu`` 在本机（CUDA 13.4 + 595 驱动）测出的 launch 开销是 1 ~ 1.5 µs，而老一些的 Toolkit 与驱动上常见 5 ~ 10 µs。拿别人的绝对值当基线，会直接判错"这项优化值不值得做"。

基线还得能重复出同一个数。GPU 上的单次测量抖得厉害：大规模分配时物理页的落位会影响显存通道分配，同一段代码重复跑有 ±10% 的抖动（见 :doc:`capstone` 末尾）。所以基线通常是"预热一次 + 循环多次取平均"，并且至少连跑两遍确认量级稳定，否则后面所有小于 10% 的结论都不可信。

**第三步：定位瓶颈在哪一层** 。这是流程里唯一有明确分层的环节，也是最容易做错的一步——大多数"优化无效"其实是在错误的层里改代码。按层往下走，每一层只回答一个问题：

.. list-table::
   :header-rows: 1

   * - 层
     - 手段
     - 这一层回答的问题
     - 判据
   * - 主机线程模型
     - ``std::chrono`` 包住整段调用
     - 主机是不是在空等 GPU
     - 主机侧空闲间隙占整段时间的比例
   * - 驱动提交
     - ``nsys stats`` 的 API 汇总
     - 提交、拷贝、同步各占多少
     - launch 次数 × 单次开销是否与总耗时同量级
   * - 设备时间线
     - ``nsys`` 的流视图
     - 拷贝与计算有没有真的重叠
     - 不同流的段在时间上是否交叠
   * - 单个 kernel
     - ``ncu`` 的 SpeedOfLight
     - 带宽受限还是计算受限
     - 实测吞吐占峰值的百分比
   * - warp 调度
     - ``ncu`` 的 stall reasons 与 occupancy
     - 硬件有没有被喂饱
     - 主要 stall 是等访存还是等指令依赖

这张表的顺序不是随便排的：越靠上，改动越便宜、能省下的时间越多。一处主机侧改动（把同步拷贝换成异步、把整设备同步换成等一条流）常常比调一周 kernel 参数更有效，因为上层浪费的是整段时间，下层浪费的往往只是几个百分点。

所有优化的对象其实只有四类资源：主机提交能力（约 1 µs/次）、片上存储与指令发射（shared memory 容量与 bank 带宽）、显存带宽（本机 272 GB/s 峰值）、以及 PCIe 与延迟隐藏。拿到一个新想法，先把它归到其中一类，再问"这一类当前占了多少时间"；归不进去的想法，多半不是性能优化，只是代码整理。

**第四步：一次只改一处，用同一条基线复测** 。收益小于噪声就回退，不要"顺手再改一处"。判断标准要提前定好：单机 GPU 测量里 3% 以内的差异通常是噪声，除非连跑多次都稳定出现；10% 以上才算真收益，而且还要确认不是改了数据规模或丢了校验换来的。

这条纪律在 GPU 上比在 CPU 上更必要。GPU 的执行是"一批常驻 warp 抢同一批资源"，一处改动常常同时改变三件事：occupancy、访存是否合并、指令条数。改两处之后连 profiler 都解释不清收益从哪来——常见的情形是带宽占比涨了、时间却没动，因为 occupancy 掉下去把收益吃掉了，而你无法判断该回退哪一个。

**反例：两份"以为会变快、结果没变"的实测** 。流程的价值主要在这里——它能提前算出收益的上限。

+ ``examples/14_memory_fence.cu`` 用 last-block 收尾省掉一次 launch。16M 元素时 kernel 本身有 0.27 ms，省下的几微秒被完全掩盖，实测 1.00x；把规模降到 1M（kernel 只剩几微秒）才看到约 1.15x。方向没错，错在没先量"launch 开销占 kernel 时间的比例"
+ :doc:`capstone` 的 online softmax 把算法从 5 遍降到 3 遍，按遍数算该有 1.67 倍，三档规模实测全输。原因是"5 遍"把 L2 命中的重复读也算成了显存流量，真实流量没降，收益自然不存在

前一条错在跳过了第二步，后一条错在跳过了第三步：一个不知道基准量级，一个不知道自己优化的其实是"指令数"而不是"显存流量"。

.. tip::

   动手之前先写一句预期："这项改动应该把某某时间从 A 降到 B，依据是……"。写完发现依据算不出来，说明还缺一次测量，而不是缺一次改动。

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

.. admonition:: 算子融合其实是在省 launch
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

这几条要点背后是同一件事。L1 与 shared memory 共用同一块片上存储，但 L1 的命中率由硬件决定，你无法保证下一次访问还在片上；shared memory 是显式声明、显式读写的暂存区，作用是把"一个 block 会反复用的那部分数据"一次性从显存搬上来。所以判断要不要用它，算的不是"shared 比 global 快几倍"，而是 **复用次数** ：分块矩阵乘法里，一个 32×32 的 tile 装进 shared memory 之后，里面每个元素会被 32 个不同的线程各读一次，从显存读的次数因此降到 1/32，收益全部来自这个分母变小。

``__syncthreads()`` 要写两次看着啰嗦，原因是一个 block 里同时存在"写后读"和"读后写"两种依赖。加载完 tile 必须同步一次，否则先跑到的线程会读到别的线程还没写进去的值；分块循环进入下一轮之前必须再同步一次，否则跑得快的线程已经开始用新数据覆盖 tile，跑得慢的线程还在读上一轮的数。后一种错误在 block 只有一两个 warp 时几乎不出现，等 occupancy 上来、warp 之间拉开距离才开始偶发，最容易被误判成"显存坏了"或"驱动不稳定"。

它还会吃掉 occupancy：shared memory 与寄存器一起决定每个 SM 能驻留几个 block（限制关系见 :doc:`basics` 的 occupancy 一节）。判据是运行时能问出来的那个数：``cudaOccupancyMaxActiveBlocksPerMultiprocessor`` 的返回值乘以 SM 数（``examples/13_grid_stride.cu`` 就是这样算 resident blocks 的），如果算下来只剩一两个 block，延迟隐藏就全靠这一个 block 内部的 warp，此时把 tile 再放大一档会更慢。tile 大小与 occupancy 必须一起量，不能只朝"更大的 tile 省更多访存"一个方向调。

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

补列的数要和 32 互质才有效：把行宽补到 ``STRIDE = 64`` 依然满足 ``64 % 32 == 0`` ，32 个 lane 还是落在同一个 bank，白占了内存却一点没改善。所以 padding 不是"加一列总会好"，得看 ``STRIDE`` 与 32 是否互质（33、35 都行，64、96 不行）。判断有没有冲突同样不该靠猜：``ncu`` 的 MemoryWorkloadAnalysis 里有 shared memory 的冲突计数，或者直接取 ``l1tex__data_bank_conflicts_pipe_lsu_mem_shared`` 这个指标，非零且随迭代次数线性增长就是还有冲突。

矩阵转置示例（``examples/05_transpose.cu``）用的就是同样的 padding 技巧：``tile[TILE][TILE + 1]``。

访存优化：合并、向量化与带宽上限
----------------------------------------

大部分 kernel 在优化前就已经是访存带宽受限的，这时换算法不如把访存做对。第一步是算清楚"离带宽上限还有多远"：以 ``y = a * x + y`` 为例，每个元素读 ``x`` 、读 ``y`` 、写 ``y`` ，共 12 字节访存，于是

.. code-block:: bash

    有效带宽 = 12 * n / 耗时

把这个数和 ``bandwidthTest`` 的 D2D 结果（或 ncu 的 SpeedOfLight 里 memory throughput）对比。已经达到峰值 80% 以上，说明是带宽受限，继续优化计算没有意义；只有三四成，才是访存模式有问题。

**合并访存是前提**。一个 warp 的 32 个 lane 访问连续地址时，只需要一次 128 字节的事务；如果每个 lane 的步长是 32 个元素，同样的数据量就要拆成 32 次事务，带宽利用率直接掉到 1/32。这就是为什么大多数 kernel 都应该让 ``threadIdx.x`` 对应最内层、最连续的维度。

这个 1/32 的账要立住，得看硬件怎么切请求。显存的最小传输单位是 **32 字节的 sector** ：32 个 lane 各要 4 字节，地址连续时 128 字节正好填满 4 个 sector，一次请求就能搬完；如果相邻 lane 的地址间隔 128 字节，32 个 lane 就落在 32 个不同的 sector 上，硬件必须发 32 次 DRAM 事务才能满足同一个"128 字节逻辑请求"。所以判据不是"地址连不连续"这种定性描述，而是 ``ncu`` 里的 sectors per request：完全合并的 32 位读请求大约是 4，明显大于 4 就说明有浪费，浪费的比例就是带宽损失的倍数。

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

四条坑的共同点都是让"每个 warp 实际搬了多少 sector"变大。``float3`` 是 12 字节，编译器生成不出 16 字节的向量访存指令，只能退化成三条独立的 32 位访存，而且三维数组里相邻元素的间隔通常也不是 4 字节；AoS 的步长是一个结构体，32 个 lane 一次读同一个字段，跨度就被拉到 ``32 × sizeof(struct)`` ，sector 数随之翻几倍。判据和上一段一样，还是 sectors per request，改前改后各量一次——比背"要用 SoA"这句话可靠得多。

三段式优化在同一份数据上的效果可以直接跑出来：

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

``examples/13_grid_stride.cu`` 对比一次性覆盖、grid-stride、grid-stride + ``float4`` 三种写法，并打印各自的 GB/s。RTX 4060 Laptop 上 16M 元素的实测约为 197 / 201 / 206 GB/s：前两者基本持平（带宽已经用满，grid 开多大并不影响结果），``float4`` 只多出 3% 左右。三者都只有 272 GB/s 峰值的七成多，瓶颈在带宽本身而不是指令数；如果连三四成都不到，问题多半在并行度不足或访存不合并，而不是缺向量化。

``float4`` 这一行就是本节的反例：指令数降到四分之一，耗时只少了 3%，因为省掉的是发射槽位，而卡住的是显存带宽。同理，一次性覆盖（grid = 65536）与 grid-stride（grid = 144）实测持平，也是"以为改了写法就会快、结果没变"的一例——瓶颈不在调度次数上。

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

第二行更值得琢磨：AI 已经过拐点，理论上归入计算受限，但实测只到计算峰值的 7.8%，带宽也远没跑满。这说明瓶颈既不是带宽也不是峰值算力，而是 **延迟隐藏和指令效率** ——512³ 的矩阵太小，每个 block 只有十几次分块迭代，相当一部分时间花在启动、加载 fragment 和 ``__syncthreads()`` 上。这种"两头都不挨着"的情况 Roofline 判断不出来，要靠 ``ncu`` 看 stall reasons 与 occupancy。

.. tip::

   Roofline 的正确用法是排除法：AI 远小于拐点 → 别再优化计算；AI 远大于拐点且实测接近峰值 → 已经到位；两头都不挨着 → 问题在并行度、延迟隐藏或访存模式。表中的"最少访存"指算法理论上必须搬运的字节数，实际流量通常更大（重复读、cache 行填充），所以真实 AI 往往比算出的小。

.. admonition:: 一张纸上的性能模型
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

这五条的正确用法是排他，而不是挨个看一遍。真正要先量的只有 SpeedOfLight 的两个百分比，它们直接决定后面看哪一栏：显存吞吐已经打到峰值七成以上，说明带宽到顶，别再动指令；只有三四成时才轮到 MemoryWorkloadAnalysis 查合并、sector 数与 bank conflict；两个百分比都很低（``examples/06_matmul_tiled.cu`` 在 512³ 上是计算 7.8%、带宽也远未打满），问题既不在算力也不在带宽，而在这两者之外的延迟隐藏，这时该看 Occupancy 与 stall reasons。

需要提醒的是 SpeedOfLight 的分母是"峰值持续吞吐"而非理论峰值，所以 60% ~ 70% 在这个指标上已经是很好的数字，不要拿它和本章访存优化一节里"有效带宽 / 理论峰值"的口径混用。至于量到多少就该停手，见 :doc:`capstone` 末尾的三条判据。

.. admonition:: 一个工具拆成两个
   :class: aside

   ``nvprof`` 从 CUDA 3 时代就开始服役，一条命令能同时给出 API 耗时、kernel 时间和若干硬件计数器，很多老教程里的数字都是它测的。规模变大之后它的局限暴露出来：系统级时间线与单个 kernel 的深度分析，采样方式、开销、要回答的问题都不一样，挤在一个工具里两头都做不深。

   CUDA 10（2018 年）起 ``nvprof`` 与旧的 Visual Profiler 被标记为废弃，CUDA 11 起彻底移除。接替它的是两个工具：Nsight Systems 管时间线，回答"谁在等谁"；Nsight Compute 管单个 kernel，回答"这个 kernel 卡在哪"。本节的分工就是从这次拆分来的。

   顺带提醒一句：本章每个实测数字都该带上 Toolkit 与驱动版本，因为换一代工具、换一代驱动，同一段代码的计时都会变。工具换代这件事本身就说明，性能数字从来不是脱离环境的事实。

参考：

#. https://docs.nvidia.com/nsight-systems/UserGuide/
#. https://docs.nvidia.com/nsight-compute/ProfilingGuide/#
#. https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
