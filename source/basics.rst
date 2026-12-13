入门示例与执行模型
======================

入门例子
------------

从 `cuda-samples <https://github.com/NVIDIA/cuda-samples>`_ 可以下载cuda的一些例子:

.. code-block:: bash

    git clone https://github.com/NVIDIA/cuda-samples.git
    #切换成与当前CUDA环境一致的代码版本
    version=v11.8
    git checkout $version && git switch -c $version
    #安装依赖项
    sudo apt install libopenmpi-dev libglut-dev libegl-dev libfreeimage-dev -y
    #编译
    make -j4

编译之后，可以先运行两个demo程序来检查一下CUDA是否可用。
生成的可执行文件在 ``bin/x86_64/linux/release`` 目录下

**查询设备信息** ``deviceQuery``

进入 ``bin/x86_64/linux/release`` 目录，执行 ``deviceQuery`` 程序，运行之后，典型输出如下：
  
.. code-block:: bash

    ./deviceQuery Starting...

    CUDA Device Query (Runtime API) version (CUDART static linking)

    Detected 1 CUDA Capable device(s)

    Device 0: "NVIDIA GeForce GTX 1650"
    CUDA Driver Version / Runtime Version          12.1 / 11.8
    CUDA Capability Major/Minor version number:    7.5
    Total amount of global memory:                 3904 MBytes (4093509632 bytes)
    (014) Multiprocessors, (064) CUDA Cores/MP:    896 CUDA Cores
    GPU Max Clock rate:                            1515 MHz (1.51 GHz)
    Memory Clock rate:                             6001 Mhz
    Memory Bus Width:                              128-bit
    L2 Cache Size:                                 1048576 bytes

    ......

    deviceQuery, CUDA Driver = CUDART, CUDA Driver Version = 12.1, CUDA Runtime Version = 11.8, NumDevs = 1
    Result = PASS

可以看出该GPU有14个SM，896个 ``CUDA core`` ，最后的 ``Result=PASS`` 表明运行没有问题。

**带宽测试** ``bandwidthTest``

进入 ``bin/x86_64/linux/release`` 目录，执行 ``bandwidthTest`` 程序，输出如下：

.. code-block:: bash

    [CUDA Bandwidth Test] - Starting...
    Running on...

    Device 0: NVIDIA GeForce GTX 1650
    Quick Mode

    Host to Device Bandwidth, 1 Device(s)
    PINNED Memory Transfers
        Transfer Size (Bytes)	Bandwidth(GB/s)
        32000000			6.2

    Device to Host Bandwidth, 1 Device(s)
    PINNED Memory Transfers
        Transfer Size (Bytes)	Bandwidth(GB/s)
        32000000			6.5

    Device to Device Bandwidth, 1 Device(s)
    PINNED Memory Transfers
        Transfer Size (Bytes)	Bandwidth(GB/s)
        32000000			169.8

    Result = PASS

可以看到H2D、D2H和D2D的带宽数据。

NVIDIA GPU硬件和执行模型
----------------------------

GPU与CPU相比，具有更强的计算能力，但是GPU只是一种协处理器，需要在CPU的作用下才能完成计算任务。将CPU侧称为host，GPU侧称为device，数据通常是从CPU拷贝到GPU后，在GPU上进行计算，完成后再拷贝回CPU。

**NVIDIA GPU的计算单元**

+ SM [#sm]_
+ CUDA core
+ Tensor core: 用来完成矩阵乘加运算

**NVIDIA GPU的内存层次**

+ Register
+ L1/Shared memory (SMEM)
+ Read-only memory
+ L2 cache
+ Global memory

.. [#sm] https://stevengong.co/notes/Streaming-Multiprocessor

Compute Capabilities
````````````````````````````````````````````````

介绍 [#compute_capability]_：

`"The compute capability of a device is represented by a version number, also sometimes called its “SM version”. This version number identifies the features supported by the GPU hardware and is used by applications at runtime to determine which hardware features and/or instructions are available on the present GPU."`

`"The compute capability comprises a major revision number X and a minor revision number Y and is denoted by X.Y."`

对于8.x（8 for devices based on the NVIDIA Ampere GPU architecture） [#cc_example]_：

.. code-block:: bash

    A Streaming Multiprocessor (SM) consists of:
    64 FP32 cores for single-precision arithmetic operations in devices of compute capability 8.0 and 128 FP32 cores in devices of compute capability 8.6, 8.7 and 8.9,
    32 FP64 cores for double-precision arithmetic operations in devices of compute capability 8.0 and 2 FP64 cores in devices of compute capability 8.6, 8.7 and 8.9
    64 INT32 cores for integer math,
    4 mixed-precision Third-Generation Tensor Cores supporting half-precision (fp16), __nv_bfloat16, tf32, sub-byte and double precision (fp64) matrix arithmetic for compute capabilities 8.0, 8.6 and 8.7 (see Warp Matrix Functions for details),
    4 mixed-precision Fourth-Generation Tensor Cores supporting fp8, fp16, __nv_bfloat16, tf32, sub-byte and fp64 for compute capability 8.9 (see Warp Matrix Functions for details),
    16 special function units for single-precision floating-point transcendental functions,
    4 warp schedulers.

参考：

.. [#compute_capability] https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capability
.. [#cc_example] https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities

+ https://www.myzhar.com/blog/tutorials/tutorial-nvidia-gpu-cuda-compute-capability/
+ `warp深度解析 <https://blog.51cto.com/u_15127500/3641722>`_
+ `Warp Scheduling and Divergence <https://cse.iitkgp.ac.in/~soumya/hp3/slides/warp-divr.pdf>`_
+ `CUDA Refresher <https://developer.nvidia.com/blog/tag/cuda-refresher>`_

kernel函数 [#cuda_kernel]_
````````````````````````````````````````````````

CUDA对c++语言进行了拓展，使用kernel函数来定义在NVIDIA GPU上执行的代码。

示例代码：

.. code-block:: cuda

    // Kernel definition
    __global__ void VecAdd(float* A, float* B, float* C)
    {
        int i = threadIdx.x;
        C[i] = A[i] + B[i];
    }

    int main()
    {
        ...
        // Kernel invocation with N threads
        VecAdd<<<1, N>>>(A, B, C);
        ...
    }

.. [#cuda_kernel] https://docs.nvidia.com/cuda/cuda-c-programming-guide/#kernels
