进阶与参考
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

CUDA编程参考文档
--------------------

+ `CUDA FAQ <https://developer.nvidia.com/cuda-faq>`_
+ `CUDA Toolkit Documentation <https://docs.nvidia.com/cuda/>`_
+ `CUDA python <https://nvidia.github.io/cuda-python/index.html>`_
+ `NVIDIA Deep Learning Performance <https://docs.nvidia.com/deeplearning/performance/>`_
+ `CUDA Education & Training <https://developer.nvidia.com/cuda-education-training>`_
+ `NVIDIA CUDA-X Libraries <https://developer.nvidia.com/gpu-accelerated-libraries>`_
+ `Compiling CUDA with clang <https://llvm.org/docs/CompileCudaWithLLVM.html>`_
+ `NVIDIA Ampere Architecture In-Depth <https://developer.nvidia.com/zh-cn/blog/nvidia-ampere-architecture-in-depth/>`_
+ `GPU 兼容性的那些事 <http://wsfdl.com/kubernetes/2019/05/08/versions_in_gpu.html>`_
+ `CUDATutorial <https://cuda-tutorial.github.io/index.html>`_
+ `Matching CUDA arch and CUDA gencode for various NVIDIA architectures <https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/>`_
+ https://carpentries-incubator.github.io/lesson-gpu-programming/
+ `CUDA — Memory Model <https://medium.com/analytics-vidhya/cuda-memory-model-823f02cef0bf>`_
+ `GPU Programming <http://courses.cms.caltech.edu/cs179/>`_
+ `An Efficient Matrix Transpose in CUDA C/C++ <https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc>`_

硬件规格说明
````````````````````````````````````````````````
#. `H100 <https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet>`_
#. `A100 <https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf>`_
#. `RTX A4000 <https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs21/rtx-a4000/nvidia-rtx-a4000-datasheet.pdf>`_
#. `RTX 3090 <https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/>`_

其他
````````````````````````````````````````````````

#. `Enabling GPUs in the Container Runtime Ecosystem <https://developer.nvidia.com/blog/gpu-containers-runtime/>`_
#. `Rocm <https://sep5.readthedocs.io/en/latest/index.html>`_
