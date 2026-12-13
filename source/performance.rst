性能分析与常用库
====================

CUDA程序性能分析和优化
--------------------------

程序耗时统计
````````````````````````````````````````````````

使用shared memory
````````````````````````````````````````````````

`CUDA shared memory is a type of memory accessible to all threads within the same block. It resides on the GPU chip itself, making it significantly faster to access compared to off-chip global memory.`

`Shared Memory shares on-chip storage with the L1 cache. But Shared memory is explicitly controlled by the programmer and used for inter-thread communication and data sharing, while the L1 cache is managed by the GPU hardware and helps improve memory access latency and bandwidth by caching data and instructions fetched from global memory.`

可以通过打印 ``cudaDeviceProp`` 结构体的 ``sharedMemPerBlock`` 成员来获取每个block可用的shared memory容量，如对于NVIDIA GeForce RTX 4060其大小为48KB。


参考：

#. https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory-8-x
#. https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/
#. https://medium.com/@fatlip/cuda-shared-memory-23cd1a0d4e39

性能分析工具:nsys
````````````````````````````````````````````````

其他常用库
--------------

cuDNN
````````````````````````````````````````````````

基本概念

+ ``cuDNN handle`` create/destroy
+ ``tensor descriptor`` 3D、4D、5D、XYWZ等等

3D tensor的layout为BMN，B为batch size,b=1时即GEMM操作。
4D tensor的常用layout有NCHW、NHWC、CHWN。
5D tensor的常用layout有NCDHW、 NDHWC、CDHWN。

卷积：cudnn支持NCHW、NHWC、NC/32HW32。
matmul：使用3维tensor，即BMN，layout有：(1)Packed Row-major: dim [B,M,N] with stride [MN, N, 1], （2）Packed Column-major: dim [B,M,N] with stride [MN, 1, M]

+ ``tensor core`` 算子：卷积、RNN、Multi-Head Attention

tensor core的一些注意点：

+ Make sure that the convolution operation is eligible for Tensor Cores by  avoiding any combinations of large padding and large filters.                               
+ Transform the inputs and filters to NHWC, pre-pad channel and batch size to be a multiple of 8.                               
+ Make sure that all user-provided tensors, workspace, and reserve space are  aligned to 128-bit boundaries. Note that 1024-bit alignment may deliver better performance.  

精度：

For FP16 data, Tensor Cores operate on FP16 input, output in FP16, and may accumulate in FP16 or FP32. 如果最后需要的是fp16的输出，会将fp32进行转换，保证更高精度。

                
Graph API

分为front end和backend：

#. `cuDNN frontend <https://github.com/NVIDIA/cudnn-frontend>`_
#. `cuDNN backend <https://docs.nvidia.com/deeplearning/cudnn/api/index.html#cudnn-backend-api>`_
#. `New features and application from cuDNN V8 <https://medium.com/@billchenxi/cudnn-v8-2020-4-8-gtc-5a86365d33c3>`_

重要概念：

+ ``operation`` 和 ``operation graph``
+ ``engine`` 和 ``engine config``
+ ``Heuristics`` 启发式搜索，A heuristic is a way to get a list of engine configurations that are intended to be sorted from the most performant to least performant for the given operation graph


cuDNN文档

+ https://docs.nvidia.com/deeplearning/cudnn/developer-guide/index.html
+ https://medium.com/@rohitdwivedula/minimal-cudnn-c-hello-world-example
+ https://github.com/tbennun/cudnn-training
+ https://pypi.org/project/cudnn-python-wrappers/
+ https://developer.nvidia.com/blog/cuda-graphs/
+ https://nvidia.github.io/cudnn-frontend/

cuBLAS
````````````````````````````````````````````````
文档：https://docs.nvidia.com/cuda/cublas


常用接口

cublasSgemm：

.. code-block:: CUDA

    cublasStatus_t cublasSgemm(cublasHandle_t handle,
                            cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k,
                            const float *alpha,
                            const float *A, int lda,
                            const float *B, int ldb,
                            const float *beta,
                            float *C, int ldc)

说明：cuBLAS中存储矩阵时用的是列主序(Column-major)格式，如果从c++调用此接口时，存储矩阵的数组是行主序，那么按常规m,n,k传入参数时，计算出来的是C的转置。

cuSparse
````````````````````````````````````````````````

Thrust
````````````````````````````````````````````````

Thrust是一个基于CUDA的类似c++STL的库，封装了各种常用的容器和算法

+ https://github.com/NVIDIA/thrust
+ https://thrust.github.io/


+ https://www.shuzhiduo.com/A/kmzLNoBY5G/
+ https://blog.csdn.net/Megvii_tech/article/details/122053556
