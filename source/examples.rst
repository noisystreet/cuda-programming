更多例子
============

数组相加
````````````````````````````````````````````````

矩阵乘法
````````````````````````````````````````````````

+ https://bluewaters.ncsa.illinois.edu/liferay-content/image-gallery/content/BLA-final
+ https://www.quantstart.com/articles/Matrix-Matrix-Multiplication-on-the-GPU-with-Nvidia-CUDA/
+ 矩阵乘法的 CUDA 实现、优化及性能分析
+ https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/
 
event
````````````````````````````````````````````````

https://www.bbsmax.com/A/mo5k6k1LJw/
CUDA  events可以用来控制同步，包括cpu/gpu的同步、gpu上不同engine的同步和gpu之间的同步。
此外，Event可以用来检查gpu的操作时长。它能够向CUDA  stream进行记录（record），cpu会等待event记录的这个地方完成才能执行下一步。所以Event可以统计GPU上面某一个任务或者代码段的精确运行时间。

.. code-block:: cuda
    :linenos:

    cudaEvent_t start_k1, stop_k1,
    //创建event
    cudaEventCreate(&start_k1);
    cudaEventCreate(&start_k2);

    cudaEventRecord(start_k1);
    ... //some device code
    cudaEventRecord(stop_k1);
    //计算时间之前进行event sync
    cudaEventSynchronize(start_k1);
    cudaEventSynchronize(stop_k1);
    cudaEventElapsedTime(&milliseconds_k1, start_k1, stop_k1);
    //销毁event
    cudaEventDestroy(start_k1)
    cudaEventDestroy(stop_k1)

stream
````````````````````````````````````````````````

#. https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
#. https://lulaoshi.info/gpu/python-cuda/streams.html

CUDA streams用来管理执行单元的并发操作，在一个流中，操作是串行的按序执行的，但是在不同的流中操作就可以同时执行。前面的block和thread用于kernel内的并行，

由于异构计算的硬件特性，CUDA中以下操作是相互独立的：

+ 主机端上的计算
+ 设备端的计算（核函数）
+ 数据从主机和设备间相互拷贝
+ 数据从设备内拷贝或转移
+ 数据从多个GPU设备间拷贝或转移
  
针对这种互相独立的硬件架构，CUDA使用多流作为一种高并发的方案：把一个大任务中的上述几部分拆分开，放到多个流中，每次只对一部分数据进行拷贝、计算和回写，并把这个流程做成流水线。因为数据拷贝不占用计算资源，计算不占用数据拷贝的总线（Bus）资源，因此计算和数据拷贝完全可以并发执行。将数据拷贝和函数计算重叠起来，形成流水线，能获得非常大的性能提升。
通过使用stream，则可以实现：

+ 多个kernel的并发
+ kernel计算和数据拷贝的重叠
+ CPU和GPU的并发
+ 多GPU的并发

例子，memcpy和kernel执行分别在四个stream中并发执行：

.. code-block:: bash
    :linenos:

    cudaStream_t stream1, stream2, stream3, stream4 ;
    cudaStreamCreate(&stream1) ;
    cudaStreamCreate(&stream2) ;

    ...
    cudaMalloc(&dev1, size) ;
    cudaMallocHost(&host1, size) ;
    …
    cudaMemcpyAsync(dev1, host1, size, H2D, stream1) ;
    kernel2 <<< grid, block, 0, stream2 >>>(…, dev2, …) ;
    kernel3 <<< grid, block, 0, stream3 >>>(…, dev3, …) ;
    cudaMemcpyAsync(host4, dev4, size, D2H, stream4) ;

在cuda7之前，没有显式指定流，会隐式指定一个空流（默认流），它要同步设备上的所有操作。一个设备会产生一个空流。其它流的工作完成之后空流的工作才能开始，空流工作完成后其它流才能开始。cuda7版本增加了新的特性，可以选择每一个主机线程使用独立的空流，即一个线程一个空流，避免了原来空流的按序执行。

启动每个线程一个空流的方法:

#. 方法1

    .. code-block:: bash

        nvcc --default-stream per-thread

#. 方法2，在include CUDA头文件前加入以下内容

    .. code-block:: c++

        #define CUDA_API_PER_THREAD_DEFAULT_STREAM

CUDA instrinsics
````````````````````````````````````````````````

可以方便地实现一些常用操作，如fp16和bf16类型的数学函数，SIMD函数调用等等

+ https://ion-thruster.medium.com/an-introduction-to-writing-fp16-code-for-nvidias-gpus-da8ac000c17f
+ https://docs.nvidia.com/cuda/cuda-math-api/index.html

Tensor core相关接口
````````````````````````````````````````````````

tensor core对外的接口是wmma，文档：https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/

例子：

.. code-block:: CUDA

    #include <iostream>
    #include <vector>
    #include <random>
    #include <algorithm>

    //cuda headers
    #include <cuda_runtime.h>
    #include <cuda_fp16.h>
    #include <mma.h>

    using namespace nvcuda;

    const int WARP_SIZE=32;
    const int M = 16;
    const int N = 16;
    const int K = 16;

    __global__ void gemm_kernel(half *a, half *b, float *c, int m, int n, int k) {
        // 声明片段
        wmma::fragment<wmma::matrix_a, M, N, K, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, M, N, K, half, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, M, N, K, float> c_frag;

        // 初始化累加器片段为0
        wmma::fill_fragment(c_frag, 0.0f);

        // 加载矩阵A和B的片段
        wmma::load_matrix_sync(a_frag, a, K);
        wmma::load_matrix_sync(b_frag, b, K);

        // 执行矩阵乘法累加操作
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        // 将结果存储到矩阵C
        wmma::store_matrix_sync(c, c_frag, N, wmma::mem_row_major);
    }

    //初始化
    void random_init_half(std::vector<half> &hv) {
        std::mt19937 engine;
        std::normal_distribution<float> dist;
        std::vector<float> v(hv.size());
        std::generate(v.begin(), v.end(), [&]() { return __float2half(dist(engine)); });
        for(auto i=0;i<hv.size();i++) {
            hv[i] = __float2half(v[i]);
        }
    }

    int main() {
        // 分配主机内存
        std::vector<half> h_a(M*K);
        std::vector<half> h_b(K*N);
        std::vector<float> h_c(M*N);

        // 初始化矩阵A和B
        random_init_half(h_a);
        random_init_half(h_b);

        // 分配设备内存
        half *d_a, *d_b;
        float *d_c;
        cudaMalloc(&d_a, M * K * sizeof(half));
        cudaMalloc(&d_b, K * N * sizeof(half));
        cudaMalloc(&d_c, M * N * sizeof(float));

        // 将数据从主机拷贝到设备
        cudaMemcpyAsync(d_a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * sizeof(half), cudaMemcpyHostToDevice);

        gemm_kernel<<<1, WARP_SIZE>>>(d_a, d_b, d_c, M, N, K);

        // 将结果从设备拷贝回主机
        cudaMemcpyAsync(h_c.data(), d_c, h_c.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // 打印结果
        std::cout << "check Result matrix C:" << std::endl;
        for (auto i = 0; i < M; i++) {
            for (auto j = 0; j < N; j++) {
                float sum = 0;
                for (auto k = 0; k < K; k++) {
                    sum += __half2float(h_a.at(i * K + k)) * __half2float(h_b.at(k*N + j));
                }
                const float eps=1e-4;
                if(fabs(sum-h_c.at(i*N+j))>eps) {
                    std::cout<<"C["<<i<<"]["<<j<<"]="<<h_c.at(i*N+j)<<std::endl;
                    std::cout<<"Ref="<<sum<<std::endl;
                    std::cout<<"error"<<std::endl;
                    exit(EXIT_FAILURE);
                }
            }
        }

        // 释放内存
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }
