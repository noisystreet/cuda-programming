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

.. code-block:: cuda

    #include <cuda_fp16.h>
    #include <mma.h>

    namespace wmma = nvcuda::wmma;

    constexpr int WM = 16;
    constexpr int WN = 16;
    constexpr int WK = 16;

    __global__ void wmma_matmul(const half* a, const half* b, float* c,
                                int m, int n, int k) {
        wmma::fragment<wmma::matrix_a, WM, WN, WK, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WM, WN, WK, half, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, WM, WN, WK, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        int tile_row = blockIdx.y * WM;
        int tile_col = blockIdx.x * WN;
        for (int t = 0; t < k; t += WK) {
            // ldm 是行主序矩阵的 leading dimension：A 为 K，B 为 N
            wmma::load_matrix_sync(a_frag, a + tile_row * k + t, k);
            wmma::load_matrix_sync(b_frag, b + t * n + tile_col, n);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(c + tile_row * n + tile_col, c_frag, n,
                                wmma::mem_row_major);
    }

    // 主机侧启动：每个 block 一个 warp，负责一个 16×16 的输出分块
    dim3 grid(n / WN, m / WM);
    wmma_matmul<<<grid, 32>>>(d_a, d_b, d_c, m, n, k);
    cudaDeviceSynchronize();  // 同步完成后再把结果拷贝回主机

使用 WMMA 时需要注意：

+ ``load_matrix_sync`` 的最后一个参数是矩阵的 leading dimension，行主序下 A 是 K、B 是 N，传错会得到错误结果
+ 矩阵维度必须是 16 的倍数，且每个 warp 负责一个 16×16 的输出分块
+ kernel launch 是异步的，D2H 拷贝前要有正确的同步
+ WMMA 是较早期的 Tensor Core 接口；在新架构上还可以使用更底层的 ``mma`` PTX 指令（支持更大分块和混合精度），以及 TMA、WGMMA 等特性
