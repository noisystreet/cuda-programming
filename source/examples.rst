入门示例：从第一个 kernel 开始
====================================

本章示例源码位于仓库根目录的 ``examples/`` 下，均包含错误检查和结果校验，可直接编译运行：

.. code-block:: bash

    make -C examples        # 编译全部示例，产物在 examples/bin/ 下
    make -C examples run    # 依次运行全部示例
    make -C examples clean  # 清理编译产物

示例统一按 C++20 编写，输出用 ``std::cout << std::format(...)`` 而不是 ``printf`` ，格式串里的占位符是 ``{}`` （如 ``{:8.3f}`` 表示宽度 8、保留 3 位小数），参数类型由编译器检查，写错直接编译失败。唯一的例外是 kernel 内部：设备侧没有 ``std::format`` 和 ``std::cout`` ，那里仍然用 CUDA 自带的 ``printf`` （见 ``01_hello.cu`` ）。

示例一览
------------

下表是全部示例的索引。标"本章"的在本章展开讲解，标 :doc:`patterns` 的在下一章并行模式实战里展开，其余的放在对应专题章节——那里有机制解释和完整的性能数据：

.. list-table::
   :header-rows: 1

   * - 文件
     - 内容
     - 详细讨论
   * - ``01_hello.cu``
     - 查询设备信息并启动第一个 kernel
     - :doc:`basics`
   * - ``02_vector_add.cu``
     - 向量加法：线程索引与边界检查
     - 本章
   * - ``03_event_timing.cu``
     - 用 event 统计 kernel 耗时
     - :doc:`async`
   * - ``04_streams_pipeline.cu``
     - 单流 vs 4 流流水线
     - :doc:`async`
   * - ``05_transpose.cu``
     - 矩阵转置：朴素 vs shared memory 分块
     - :doc:`performance`
   * - ``06_matmul_tiled.cu``
     - 分块矩阵乘
     - :doc:`patterns`
   * - ``07_matmul_wmma.cu``
     - WMMA 实现 Tensor Core 矩阵乘
     - :doc:`advanced`
   * - ``08_warp_divergence.cu``
     - warp 分歧：两条分支被串行执行
     - :doc:`basics`
   * - ``09_reduction.cu``
     - 归约的三种写法
     - :doc:`patterns`
   * - ``10_atomics.cu``
     - 直方图的原子竞争与 shared 私有化
     - :doc:`patterns`
   * - ``11_bank_conflict.cu``
     - bank conflict 与 padding 的效果
     - :doc:`performance`
   * - ``12_driver_api.cu``
     - Driver API：context / module / 运行时加载 cubin
     - :doc:`api`
   * - ``13_grid_stride.cu``
     - grid-stride loop 与 ``float4`` 向量化
     - 本章
   * - ``14_memory_fence.cu``
     - ``__threadfence`` 与单段式归约
     - :doc:`patterns`、:doc:`memory_model`
   * - ``15_warp_primitives.cu``
     - warp 聚合直方图与前缀和
     - :doc:`patterns`
   * - ``16_launch_overhead.cu``
     - kernel launch 的主机侧开销
     - 本章
   * - ``17_cuda_graph.cu``
     - CUDA Graph 录制与重放
     - :doc:`async`
   * - ``18_ptx_intrinsics.cu``
     - 特殊寄存器、inline PTX、``cp.async``
     - :doc:`advanced`
   * - ``19_tensorcore_tf32.cu``
     - FP32 / TF32 / FP16 的精度与吞吐对照
     - :doc:`advanced`
   * - ``20_multi_gpu.cu``
     - 设备枚举、P2P、跨卡拷贝
     - :doc:`multi_gpu`
   * - ``21_stream_priority.cu``
     - 跨流 event 依赖与流优先级
     - :doc:`async`
   * - ``22_cublas_gemm.cu``
     - cuBLAS GEMM：FP32 与 TF32 对照
     - :doc:`libraries`
   * - ``23_cub_and_thrust.cu``
     - CUB 的 reduce/scan/sort 与 Thrust 对照
     - :doc:`libraries`
   * - ``24_unified_memory.cu``
     - 统一内存的页错误、prefetch 与 advise
     - :doc:`memory_management`
   * - ``25_malloc_async.cu``
     - ``cudaMallocAsync`` 内存池的分配开销
     - :doc:`memory_management`
   * - ``26_softmax_basic.cu``
     - softmax：一行一线程 vs 一行一 block
     - :doc:`capstone`
   * - ``27_softmax_online.cu``
     - softmax：把两遍统计合并成一遍（online）
     - :doc:`capstone`
   * - ``28_softmax_vec.cu``
     - softmax：``float4`` 向量化 + warp 级归约
     - :doc:`capstone`

另外 ``driver_kernel.cu`` 只编成 cubin，供 ``12_driver_api`` 在运行时加载，本身不是独立示例。

入门三例怎么读
------------------

这一章只留三个最容易上手的示例，读法都一样。每节固定四段：先给完整程序（``literalinclude`` 引的是 ``examples/`` 下能直接编译的源码，不是节选伪代码）→ 再讲这一版相对上一版改了哪几个点、为什么必须这么改 → 然后是本机实测数字（RTX 4060 Laptop，数据规模和测量条件都写在正文里）→ 最后是这一类写法容易踩的坑。

建议先把 ``make -C examples run`` 跑一遍，再自己改数据规模、block 大小重跑，看耗时怎么变。绝对值会随 GPU 状态浮动，同一个程序不同时刻能差出几个百分点，比值才稳定——所以下文给数字时也强调比值。

数组相加
------------

向量加法演示最基本的线程索引计算、边界检查和主机/设备间数据传输。完整代码见 ``examples/02_vector_add.cu``，核心 kernel 只做一件事：算出全局线程号，越界就退出。

.. literalinclude:: ../examples/02_vector_add.cu
   :language: cuda
   :start-at: __global__ void vec_add
   :end-before: int main()

主机侧按元素总数向上取整算出 block 数，再启动 kernel：

.. literalinclude:: ../examples/02_vector_add.cu
   :language: cuda
   :start-at: const int block = 256;
   :end-before: CUDA_CHECK_LAST();

主机侧调用顺序为：``cudaMalloc`` 分配设备内存 → ``cudaMemcpy`` 拷贝输入 → 启动 kernel → ``cudaDeviceSynchronize`` （或隐式同步的 ``cudaMemcpy`` ）等待完成 → 拷贝结果回主机 → ``cudaFree`` 释放。

.. admonition:: 旁注 · 最早买单的是谁
   :class: aside

   CUDA 刚问世时最积极的用户不是互联网公司，而是两类算力早就卡住的行业：油气勘探的地震数据处理，和金融的衍生品定价。前者的核心是偏移成像，本质上是海量数据在规则网格上的逐点累加；后者是蒙特卡洛，把同一条定价公式放到几十万条随机路径上各算一遍。两者都符合这一节示例的形状——线程之间不通信，只有大量同构的读写与浮点运算。

   这也是 GPU 计算被接受的典型路径：先在"算得起、等不起"的场景里替换成片的 CPU 集群，再随着工具链成熟扩散到其他领域。

   所以别小看 ``vec_add`` ：它是这类负载的最小骨架，索引与边界写对了，剩下的就只是搬数据和算数学。

访存带宽：grid-stride 与向量化
----------------------------------

数组相加这类 kernel 的瓶颈在显存带宽而不是计算，写法差别直接反映在 GB/s 上。``examples/13_grid_stride.cu`` 在同一份 16M 元素的数据上对比三种写法：

+ 一次性覆盖：线程数等于元素数，grid = 65536
+ grid-stride loop：grid 固定为"SM 数 × 每 SM 驻留 block 数"，与数据规模无关
+ grid-stride + ``float4`` ：每个线程一次搬运 16 字节

第二种（grid-stride loop）和第三种（``float4`` 向量化）的 kernel 如下，第一种与前面的 ``vec_add`` 结构相同：

.. literalinclude:: ../examples/13_grid_stride.cu
   :language: cuda
   :start-at: // 2. grid-stride loop
   :end-before: // 3. 在 grid-stride

向量化版本把"每个线程处理一个 float"换成"每次搬运 4 个 float"，循环结构与 grid-stride 完全一致：

.. literalinclude:: ../examples/13_grid_stride.cu
   :language: cuda
   :start-at: // 3. 在 grid-stride
   :end-before: // 对同一份输入依次跑多次

程序会打印每种写法的 grid、耗时和带宽（``12 * n / 耗时``，因为每个元素读 x、读 y、写 y）。grid 一栏能直接看出 65536 与 144 的差别；最后一行的 ``verify float4: PASS`` 校验向量化版本的结果。在 RTX 4060 Laptop 上实测，三种写法的带宽分别约为 197 / 201 / 206 GB/s —— 都只有显存带宽峰值（272 GB/s）的七成多，说明这个 kernel 已经被带宽卡住，换写法只能在几个百分点上打转。

.. code-block:: bash

    make -C examples && ./examples/bin/13_grid_stride

注意 ``float4`` 要求指针 16 字节对齐（``cudaMalloc`` 的返回值满足），且元素总数要是 4 的倍数，否则尾部元素会漏算。理论上限与优化思路见 :doc:`basics` 的 grid-stride 一节和 :doc:`performance` 的访存优化一节。

launch 开销
----------------

一次 launch 的提交开销与 kernel 工作量无关，kernel 越短它占比越高。``examples/16_launch_overhead.cu`` 分别测了主机提交耗时与连续 launch 的平均耗时，并对比"多次 launch"与"一次 launch"：

.. literalinclude:: ../examples/16_launch_overhead.cu
   :language: cuda
   :start-at: // 主机侧提交耗时
   :end-before: int main()

本机（CUDA 13.4 + 595 驱动）实测：空 kernel 约 1.2 µs/次，单 block 小 kernel 约 1.4 µs/次；同样 4096 个 block 的工作量，拆成 4096 次 launch 要 5.902 ms，合并成 1 次只要 0.005 ms。判据与用法见 :doc:`performance` 的 kernel launch 开销一节；把固定序列压成一次提交的做法见 :doc:`async` 的 CUDA Graph 一节。

.. admonition:: 旁注 · CUDA Graph 是怎么来的
   :class: aside

   那 1.2 µs 的提交开销在单个 kernel 上无关紧要，但对深度学习里成百上千个小 kernel 串成的流程就成了主要成本：主机来不及提交，GPU 中间就出现空隙。NVIDIA 的应对是把一段固定的 launch 序列录制成图，之后一次提交整张图，主机侧只剩一次调用。

   CUDA Graph 在 CUDA 10（2018 年）正式提供，动机和本节测出的数字直接对应——它不指望让单个 kernel 变快，而是把"提交"的摊销成本压到接近零。

   代价是图里的形状、指针与参数都要固定，数据规模一变就得重录。所以它适合形状稳定的迭代式流程，不适合每个 batch 形状都不同的算子。

下一步
----------

上面三个示例都是"一个线程算一个元素"的形状，线程之间不交换任何数据。真实的算子很少这么简单：数据要复用、结果要合并、多个线程要写同一个地址，这些都是在逐元素并行的基础上再加一层约束。下一步读 :doc:`patterns` ，那里用矩阵乘、归约、原子和 warp 原语把这几种情况一条条展开。
