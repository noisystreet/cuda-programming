CUDA API 与 NVCC
====================

CUDA API
------------

CUDA API可以分为 ``driver API`` 和 ``runtime API`` ，对应的函数分别以 ``cu`` 和 ``cuda`` 开头， ``driver API`` 是更加偏底层的接口。一般使用 ``runtime API`` 即可。下面介绍的均为 ``runtime API`` 。

一些概念
````````````````````````````````````````````````

+ ``grid`` 一个kernel所启动的所有线程称为一个网格
+ ``block`` grid由三维结构的block组成
+ ``thread`` 一个block由多个线程组成

grid、block和thread都是软件逻辑层面的概念。CUDA的设备在实际执行过程中，会以block为单位。把一个个block分配给SM进行运算；而block中的thread又会以warp（线程束）为单位，对thread进行分组计算。目前CUDA的warp大小都是32，也就是说32个thread会被组成一个warp来一起执行。同一个warp中的thread执行的指令是相同的，只是处理的数据不同。

基本上warp分组的动作是由SM自动进行的，会以连续的方式来做分组。比如说如果有一个block 里有128 个thread 的话，就会被分成四组warp，实际上，warp 也是CUDA 中每一个SM 执行的最小单位；
kernel在调用时必须通过 ``<<<grid, block>>>`` 来指定kernel所使用的线程数及结构。
可以使用nvprof分析CUDA程序中的函数的执行开销

+ `CUDA 深入理解threadIdx <https://www.cnblogs.com/zzzsj/p/14866103.html>`_

CUDA程序和编译
````````````````````````````````````````````````

CUDA程序使用 CUDA toolkit中的 ``nvcc`` 编译器进行编译，流程如下 [#compile_workflow]_：

CUDA源文件中可以同时包含host代码和device代码，nvcc首先将device代码和host代码分开，然后：

#. 将device代码编译成汇编格式(``PTX`` 代码)或二进制目标文件(``cubin``)。
#. 将host代码中调用kernel函数的地方（即 ``<<<...>>>``）替换为相应的CUDA runtime接口，以从 ``PTX`` 或者 ``cubin`` 中加载和执行各个编译后的kernel函数。

.. [#compile_workflow] https://docs.nvidia.com/cuda/cuda-c-programming-guide/#compilation-workflow


编译CUDA程序的cmake文件
````````````````````````````````````````````````
假设CUDA程序只包含了头文件和.cu文件，那么可以使用下面的CMakeLists.txt进行构建：

.. code-block:: cmake

    cmake_minimum_required(VERSION 3.20)

    project(cuda_test)
    enable_language(CXX CUDA)

    # https://cmake.org/cmake/help/latest/module/FindCUDAToolkit.html
    find_package(CUDAToolkit REQUIRED)

    file(GLOB SRC *.cu *.h)

    add_executable(a.out ${SRC})
    target_link_libraries(a.out CUDA::cublas) #如果需要使用cublas库的话加上这一行

常用头文件：

.. code-block:: c++

    #include <cuda_runtime.h>
    #include <device_launch_parameters.h>

注意：在编译CUDA程序时一定要根据 ``compute capability`` 设置匹配的编译选项，否则可能计算结果错误。

CUDA数据类型扩展
````````````````````````````````````````````````

除了常见的 ``float/double/int`` 等数据类型之外，CUDA还支持一些扩展数据类型，如：

+ ``half`` ：定义在 ``cuda_fp16.h`` 头文件中
+ ``nv_bfloat16`` ：定义在 ``cuda_bf16.h`` 头文件中

参考：https://docs.nvidia.com/cuda/cuda-math-api/


CUDA函数和变量修饰符
````````````````````````````````````````````````

由于GPU是异构模型，需要区分host和device上的代码，在CUDA中对C语言进行的扩展，通过修饰符来区分host和device上的函数和变量。

函数类型修饰符：

+ ``__global__`` 从host调用，在device上执行，（一些特定的GPU也可以从device上调用），返回类型必须是 ``void`` ，不支持可变参数参数，不能是类的成员函数。用 ``__global__`` 定义的kernel函数是异步的，这意味着host不会等待kernel执行完就执行下一步。
+ ``__device__`` 从device调用，在device上执行，不可以和 ``__global__`` 同时用。
+ ``__host__`` 从host上调用，在host上执行，一般省略不写，不可以和 ``__global__`` 同时用，但可和 ``__device__`` 同时用，此时函数会在device和host都编译。

由 ``__global__`` 或者 ``__device__`` 修饰的函数称为kernel函数

kernel函数中对C++语言标准的支持见：https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#c-language-support

变量类型修饰符：

+ ``__device__`` ：用来定义设备内存变量
+ ``__shared__`` ：用来定义共享内存变量
+ ``__constant__`` ：用来定义常量内存
+ ``thread_local`` 变量，定义在kernel函数内，被线程私有。

常用内置变量
````````````````````````````````````````````````

+ ``gridDim``
+ ``blockDim``
+ ``blockIdx`` 线程块的索引
+ ``threadIdx`` 线程块内线程的索引
+ ``warpSize``

这些内置变量常用于在kernel函数中获取线程和blockID。

内置 ``dim3`` 结构体和 ``uint3`` 结构体：

.. code-block:: c++
    :linenos:

    struct __device_builtin__ uint3
    {
        unsigned int x, y, z;
    };
    struct __device_builtin__ dim3
    {
        unsigned int x, y, z;
    #if defined(__cplusplus)
    #if __cplusplus >= 201103L
        __host__ __device__ constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
        __host__ __device__ constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
        __host__ __device__ constexpr operator uint3(void) const { return uint3{x, y, z}; }
    #else
        __host__ __device__ dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
        __host__ __device__ dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
        __host__ __device__ operator uint3(void) const { uint3 t; t.x = x; t.y = y; t.z = z; return t; }
    #endif
    #endif /* __cplusplus */
    };

设备管理API
````````````````````````````````````````````````

.. code-block:: c++

    __host__            cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int device)
    __host__ __device__ cudaError_t cudaGetDeviceCount (int* count)
    __host__ __device__ cudaError_t cudaGetDevice(int* device)
    __host__            cudaError_t cudaSetDevice(int device)
    __host__ __device__ cudaError_t cudaDeviceSynchronize(void)
    __host__            cudaError_t cudaDeviceReset(void)

内存管理API
````````````````````````````````````````````````

.. code-block:: c++

    __host__            cudaError_t cudaMemGetInfo(size_t* free, size_t* total)
    //memset
    __host__            cudaError_t cudaMemset(void* devPtr, int  value, size_t count)
    __host__ __device__ cudaError_t cudaMemsetAsync(void* devPtr, int  value, size_t count, cudaStream_t stream = 0)
    //malloc
    __host__ __device__ cudaError_t cudaMalloc(void** devPtr, size_t size) 
    __host__            cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int  flags = cudaMemAttachGlobal) 
    __host__            cudaError_t cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) 
    __host__            cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int  flags)
    //memcpy 
    __host__            cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) 
    __host__ __device__ cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = 0) 
    __host__            cudaError_t cudaMemPrefetchAsync(const void* devPtr, size_t count, int  dstDevice, cudaStream_t stream = 0) 
    __host__            cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice) 
    //free
    __host__ __device__ cudaError_t cudaFree(void* devPtr) 
    __host__            cudaError_t cudaFreeHost(void* ptr)

事件（Event）管理API
````````````````````````````````````````````````

.. code-block:: c++
    
    __host__            cudaError_t cudaEventCreate(cudaEvent_t* event)
    __host__ __device__ cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int  flags)
    __host__ __device__ cudaError_t cudaEventDestroy(cudaEvent_t event)
    __host__            cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end)
    __host__            cudaError_t cudaEventQuery(cudaEvent_t event)
    __host__ __device__ cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0)
    __host__            cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream = 0, unsigned int  flags = 0)
    __host__            cudaError_t cudaEventSynchronize(cudaEvent_t event) 

流（Stream）管理API
````````````````````````````````````````````````

.. code-block:: c++

    __host__            cudaError_t cudaStreamCreate(cudaStream_t* pStream) 
    __host__ __device__ cudaError_t cudaStreamDestroy(cudaStream_t stream) 
    __host__ __device__ cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int  flags) 
    __host__            cudaError_t cudaStreamGetId(cudaStream_t hStream, unsigned long long* streamId) 
    __host__            cudaError_t cudaStreamQuery(cudaStream_t stream) 
    __host__            cudaError_t cudaStreamSynchronize(cudaStream_t stream) 
    __host__ __device__ cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int  flags = 0) 

错误处理API
````````````````````````````````````````````````
.. code-block:: c++

    cudaError_t 枚举
    cudaGetLastError()
    cudaGetErrorString()

CUDA环境变量
````````````````````````````````````````````````

常用的环境变量：

+ ``CUDA_VISIBLE_DEVICES``：用于设置环境中可用的CUDA设备
+ ``CUDA_LAUNCH_BLOCKING``：用于设置CUDA程序同步执行

其他环境变量参考相应文档 [#cuda_env]_。

.. [#cuda_env] https://docs.nvidia.com/cuda/cuda-c-programming-guide/#env-vars

NVCC
--------

列出支持的代码生成选项

.. code-block:: bash

    nvcc -arch-ls -code-ls

典型输出如下：

.. code-block:: bash

    arch=compute_50,code=sm_50
    arch=compute_52,code=sm_52
    arch=compute_53,code=sm_53
    arch=compute_60,code=sm_60
    arch=compute_61,code=sm_61
    arch=compute_62,code=sm_62
    arch=compute_70,code=sm_70
    arch=compute_72,code=sm_72
    arch=compute_75,code=sm_75
    arch=compute_80,code=sm_80
    arch=compute_86,code=sm_86
    arch=compute_87,code=sm_87
    arch=compute_89,code=sm_89
    arch=compute_90,code=sm_90

生成PTX文件：

.. code-block:: bash

    nvcc -ptx -arch=sm_86 main.cu -o main.ptx

参考文档：

+ https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/
