进阶主题
==============

多GPU编程
-------------

使用多块 GPU 时，常用流程如下：

+ 设备选择：用 ``cudaGetDeviceCount`` 查询设备数量，用 ``cudaSetDevice`` 绑定当前线程使用的 GPU；也可以用环境变量 ``CUDA_VISIBLE_DEVICES`` 控制进程可见的设备
+ 任务划分：按数据并行或模型并行把工作拆到多块 GPU，每块 GPU 使用各自的内存、stream 和 event
+ 点对点访问：先用 ``cudaDeviceCanAccessPeer`` 检查两块 GPU 是否支持 P2P，再用 ``cudaDeviceEnablePeerAccess`` 开启，之后可以用 ``cudaMemcpyPeerAsync`` 跨卡直接拷贝
+ 跨卡同步：卡内同步用 stream/event，跨卡可以用 event 配合 ``cudaStreamWaitEvent``；多卡集合通信更常用 NCCL
+ 集合通信：`NCCL <https://developer.nvidia.com/nccl>`_ 提供 AllReduce、AllGather、ReduceScatter、Broadcast 等接口，PyTorch DDP/FSDP 的底层通信即基于 NCCL

注意事项：

+ 多卡并发受 PCIe/NVLink 拓扑限制，可用 ``nvidia-smi topo -m`` 查看连接方式
+ 跨卡拷贝带宽远低于卡内显存带宽，应尽量减少频繁的跨卡数据搬运和同步
+ 多进程、一进程一卡通常比单进程多线程多卡更简单，PyTorch 中一般用 ``torchrun`` 启动

CUDA Graph
-------------

一次 kernel launch 的提交开销在 1~1.5 µs 量级（见 :doc:`performance` 的 kernel launch 开销一节）。当一段计算由几十上百个短 kernel 串起来时，GPU 算完了常常在等主机下一次提交，主机侧反而成了瓶颈。CUDA Graph 的办法是把"固定的 launch 序列"录制一次，之后每次只提交一个 graph launch。

三个核心概念：

+ **graph**：录下来的任务序列，包含 kernel、memcpy 以及它们之间的依赖关系
+ **exec**：把 graph 实例化成可执行计划（``cudaGraphExec_t`` ），实例化时会做一次优化（节点合并、资源预分配），所以只做一次
+ **capture**：一种录制方式，在 stream 上照常写 launch 代码，前后包上 ``cudaStreamBeginCapture`` / ``cudaStreamEndCapture``

``examples/17_cuda_graph.cu`` 把 8 个 stage 的 kernel 序列录成图，再和逐个 launch 对比：

.. literalinclude:: ../examples/17_cuda_graph.cu
   :language: cuda
   :start-at: // 图方式：
   :end-before: double time_ms(

本机实测（8 stage × 200 轮，每个 stage 处理 256K 个 float）：

.. list-table::
   :header-rows: 1

   * - 提交方式
     - 总耗时
     - 每轮
     - 摊到每次 launch
   * - 逐个 launch
     - 4.707 ms
     - 0.0235 ms
     - 2.94 µs
   * - graph 重放
     - 3.848 ms
     - 0.0192 ms
     - 2.41 µs

每轮 1.22x。收益不算惊艳，原因是这里的 kernel 本身要跑 1.5 µs 左右，launch 开销只占一半；把 stage 换成更短的 kernel（或者像 PyTorch 那样在 Python 侧逐层发起），提交占比会大幅上升，收益随之放大。PyTorch 的 ``torch.cuda.graphs``、TensorRT 的 engine、cuDNN/cuBLAS 的内部实现走的都是同一条路。

使用要点：

+ 只有 **shape 和参数不变** 的序列才适合录图；每轮数据地址可以变，但要通过 ``cudaGraphExecKernelNodeSetParams`` 更新节点参数，或者干脆只用录制时固定的缓冲
+ 捕获期间不能调用同步 API（``cudaDeviceSynchronize``、不带 stream 的 ``cudaMemcpy``），否则 capture 直接失败或录进错误的依赖
+ 同一个 ``cudaGraphExec_t`` 可以反复 launch，但不能并发 launch——必须等上一次执行完成
+ 实例化本身有成本（数十微秒到毫秒级），只跑一两次的场景不要用 graph

.. note::

   除 stream capture 外，还有显式构图 API（``cudaGraphAddKernelNode``、``cudaGraphAddMemcpyNode`` 等），适合任务序列在运行时才确定的场景；capture 更适合"已有代码不想改"的情况。另外 ``cudaGraphUpload`` 可以提前把图传到设备，进一步降低首次 launch 的延迟。

PTX
-------

PTX（Parallel Thread Execution）是 NVIDIA 定义的虚拟指令集。``nvcc`` 编译 CUDA C++ 时先生成 PTX，再由 ``ptxas`` 针对具体 GPU 架构编译成 SASS；fatbin 中可以同时包含 PTX 和多个架构的 cubin，用于跨架构兼容和即时编译（JIT）。

生成和查看 PTX/SASS：

.. code-block:: bash

    nvcc -ptx -arch=sm_89 kernel.cu -o kernel.ptx   # 生成 PTX
    cuobjdump -ptx main                              # 查看可执行文件中的 PTX
    cuobjdump -sass main                             # 查看最终的 SASS
    nvdisasm main.cubin                              # 反汇编 cubin

也可以在 CUDA C++ 中用 inline PTX 访问底层指令或特殊寄存器：

.. code-block:: cuda

    __device__ unsigned int read_smid() {
        unsigned int smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        return smid;
    }

参考：

+ `Parallel Thread Execution ISA <https://docs.nvidia.com/cuda/parallel-thread-execution/>`_
+ `Inline PTX Assembly <https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html>`_

Tensor Core
------------

Tensor Core 对外的 warp 级编程接口是 WMMA（Warp Matrix Multiply-Accumulate），文档见 https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/ 。WMMA 以 ``16×16×16`` 的分片（fragment）为单位执行矩阵乘累加，要求矩阵维度是 16 的倍数。

下面的 kernel 计算行主序的 ``C = A * B``，A 为 M×K 的 ``half``，B 为 K×N 的 ``half``，C 为 M×N 的 ``float``。完整示例（含 CPU 结果校验）见 ``examples/07_matmul_wmma.cu``：

.. literalinclude:: ../examples/07_matmul_wmma.cu
   :language: cuda
   :start-at: namespace wmma
   :end-before: int main()

使用 WMMA 时需要注意：

+ ``load_matrix_sync`` 的最后一个参数是矩阵的 leading dimension，行主序下 A 是 K、B 是 N，传错会得到错误结果
+ 矩阵维度必须是 16 的倍数，且每个 warp 负责一个 16×16 的输出分块
+ kernel launch 是异步的，D2H 拷贝前要有正确的同步
+ WMMA 是较早期的 Tensor Core 接口；在新架构上还可以使用更底层的 ``mma`` PTX 指令（支持更大分块和混合精度），以及 TMA、WGMMA 等特性
