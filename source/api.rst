CUDA API 与 NVCC
====================

这章怎么读
--------------

这是一份"边写边查"的参考：上面是签名，下面紧跟"什么时候该用、哪里容易错"。不必从头通读，按下面的路径取用即可。

#. 先读「设备管理API」「内存管理API」「流管理API」三节，判据和误用清单够写出第一版能跑的程序
#. 结果不对时再回来读「错误处理API」，它决定了你能多快把问题钉到某一行
#. 「CUDA程序和编译」与「编译CUDA程序的cmake文件」两节等真要建工程、要发布二进制时再看；单文件实验用一行 ``nvcc`` 就够

各节的完整可运行代码都在仓库的 ``examples/`` 目录下：设备查询与第一个 kernel 见 ``examples/01_hello.cu`` ，"分配 → 拷贝 → 计算 → 回收"的完整流程见 ``examples/02_vector_add.cu`` ，错误检查宏见 ``examples/common.cuh`` ，事件计时见 ``examples/03_event_timing.cu`` ，多流流水线见 ``examples/04_streams_pipeline.cu`` ，driver API 见 ``examples/12_driver_api.cu`` ，统一内存与内存池见 ``examples/24_unified_memory.cu`` 与 ``examples/25_malloc_async.cu`` 。

CUDA API
------------

CUDA API可以分为 ``driver API`` 和 ``runtime API`` ，对应的函数分别以 ``cu`` 和 ``cuda`` 开头， ``driver API`` 是更加偏底层的接口。一般使用 ``runtime API`` 即可。下面介绍的均为 ``runtime API`` 。

一些概念
````````````````````````````````````````````````

+ ``grid`` 一个kernel所启动的所有线程称为一个网格
+ ``block`` grid由三维结构的block组成
+ ``thread`` 一个block由多个线程组成

grid、block和thread都是软件逻辑层面的概念。实际执行时 block 被分配给 SM，block 内的 thread 再以 warp（32 个线程）为单位调度。线程索引计算、warp 与 occupancy 的细节见 :doc:`basics`。

kernel在调用时必须通过 ``<<<grid, block>>>`` 来指定kernel所使用的线程数及结构。
性能分析建议使用 ``nsys`` 做整体时间线分析、``ncu`` 做单个 kernel 的瓶颈分析（``nvprof`` 已废弃，用法见 :doc:`performance`）。

+ `CUDA 深入理解threadIdx <https://www.cnblogs.com/zzzsj/p/14866103.html>`_

**什么时候用**

这一节只是把后面所有内容都要用到的三个词定下来。写 kernel 时真正要决定的只有两件事：``block`` 里放多少线程、 ``grid`` 里放多少 ``block`` 。判据来自它们各自的影响面——block 大小决定 occupancy 与 shared memory 预算，grid 大小决定覆盖多少数据。没有头绪时先取 ``block = 256`` 、 ``grid = (n + block - 1) / block`` ，跑通之后再按 :doc:`basics` 的 occupancy 一节调整。

常见误用：

+ 把 ``block`` 当成硬件执行单元。原因：实际调度单位是 warp（32 个线程），block 只是 shared memory 与 ``__syncthreads()`` 的作用域，按"一个 block 占满一个 SM"估算性能必然算错。
+ 为了"更并行"把 ``blockDim`` 开到 1024。原因：occupancy 常被寄存器和 shared memory 卡住，线程开满会挤掉同时驻留的 block 数，见 :doc:`basics` 的 occupancy 一节。
+ 以为同一 grid 内的 ``block`` 之间能直接读彼此的数据。原因：不同 block 可能不在同一时刻驻留，跨 block 共享必须落到全局内存并配合同步或原子，见 :doc:`memory_model` 。

runtime API 与 driver API 的取舍
````````````````````````````````````````````````

两者跑在同一套驱动栈上，runtime API 本质是对 driver API 的一层封装，并替你管理上下文和模块。差别集中在"需不需要运行时动态性"：

.. list-table::
   :header-rows: 1

   * - 维度
     - runtime API（ ``cuda*`` ）
     - driver API（ ``cu*`` ）
   * - 初始化
     - 隐式，首次调用时自动初始化并创建主上下文
     - 显式 ``cuInit`` ，上下文也要自己管理
   * - kernel 启动
     - ``<<<grid, block>>>`` ，参数编译期检查
     - ``cuLaunchKernel`` ，参数打包成 ``void*`` 数组，运行时才校验
   * - kernel 来源
     - 编译期链接进可执行文件
     - 运行时 ``cuModuleLoad`` 加载 PTX 或 cubin
   * - 内存接口
     - ``cudaMalloc`` / ``cudaMemcpy``
     - ``cuMemAlloc`` / ``cuMemcpyHtoD``
   * - 错误类型
     - ``cudaError_t`` + ``cudaGetErrorString``
     - ``CUresult`` + ``cuGetErrorString``

绝大多数场景用 runtime API 就够了。只有需要 **在运行时按需加载 kernel** （插件式架构、JIT 编译用户代码）、要和已有的 CUDA 上下文集成、或需要 runtime API 没有暴露的底层能力时，才值得动用 driver API。

``examples/12_driver_api.cu`` 走了一遍完整流程：

.. code-block:: cuda

    cuInit(0);                              // 初始化驱动
    cuDeviceGet(&dev, 0);
    cuDevicePrimaryCtxRetain(&ctx, dev);    // 拿到主上下文
    cuCtxSetCurrent(ctx);

    cuModuleLoad(&mod, "kernel.cubin");     // 加载模块
    cuModuleGetFunction(&fn, mod, "scale");

    void* args[] = {&d_ptr, &n_arg, &scale_arg};   // 参数按签名顺序打包
    cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, args, nullptr);

``cuLaunchKernel`` 的参数不做编译期检查，类型必须和 kernel 签名严格对应，传错通常表现为结果错误而不是报错。

另一个实际会踩的坑：``cuModuleLoad`` 传入 PTX 时由驱动做 JIT，要求 **驱动版本不低于编译该 PTX 的 toolkit**。版本落后时会报 ``the provided PTX was compiled with an unsupported toolchain`` ，此时改用 ``nvcc -cubin`` 生成的 cubin，或把 toolkit 与驱动对齐。

**什么时候用**

判据是"kernel 是否在编译期就确定"。kernel 随程序一起编译链接的，一律用 runtime API；只有在需要按需加载（插件式架构、用户自定义算子、JIT 编译用户代码）、要接管上下文与模块的生命周期、或要用 runtime 没有暴露的底层接口（VMM、跨进程共享）时才动用 driver API。两者的执行路径是同一套，别为了"更底层更快"去改写——没有这种收益。

常见误用：

+ 调了 ``cuInit`` 就直接用 ``cuMemAlloc`` 之类接口。原因：driver API 没有隐式上下文，返回的往往是 ``CUDA_ERROR_INVALID_CONTEXT`` ，必须先 ``cuCtxCreate`` 或 ``cuDevicePrimaryCtxRetain`` 并 ``cuCtxSetCurrent`` 。
+ 自建 driver 上下文之后又混用 ``cudaMalloc`` 。原因：runtime API 用的是它自己隐式创建的主上下文，两块上下文互不可见，指针跨上下文使用等于非法访问；要和 runtime 共用，得用 ``cuDevicePrimaryCtxRetain`` 取主上下文。
+ 把 ``cuLaunchKernel`` 的 ``args`` 数组指向已经离开作用域的局部变量。原因：参数按 ``void*`` 数组在 kernel 真正执行时才解引用，生命周期不够长时读到的是垃圾，表现为结果偶尔对、偶尔错。
+ 用驱动加载 PTX 就以为和 runtime 等价。原因：PTX 不是机器码，首次运行要在目标卡上 JIT，启动变慢，且受上文那条驱动版本限制。

完整流程（context / module / 运行时加载 cubin）见 ``examples/12_driver_api.cu`` ，它加载的 ``examples/driver_kernel.cu`` 只编成 cubin、不是独立示例。

CUDA程序和编译
````````````````````````````````````````````````

CUDA程序使用 CUDA toolkit中的 ``nvcc`` 编译器进行编译，流程如下 [#compile_workflow]_：

CUDA源文件中可以同时包含host代码和device代码，nvcc首先将device代码和host代码分开，然后：

#. 将device代码编译成汇编格式(``PTX`` 代码)或二进制目标文件(``cubin``)。
#. 将host代码中调用kernel函数的地方（即 ``<<<...>>>``）替换为相应的CUDA runtime接口，以从 ``PTX`` 或者 ``cubin`` 中加载和执行各个编译后的kernel函数。

.. [#compile_workflow] https://docs.nvidia.com/cuda/cuda-c-programming-guide/#compilation-workflow

**什么时候用**

平时不需要关心这条流水线：``nvcc main.cu -o main`` 或 ``examples/Makefile`` 里的规则就够。值得回头看它的场合只有三个——换卡后报架构相关的错、要发布能跑多种卡的二进制、以及怀疑某个修饰符或编译选项没生效（那就直接看 SASS）。

常见误用：

+ 以为 nvcc 只产出一份机器码。原因：默认结果是 fatbin，里面同时打包 SASS 与 PTX，运行时按设备挑一个；不理解这点就读不懂 ``no kernel image`` 这类报错。
+ 把 ``.cu`` 交给 ``g++`` 编译。原因：``<<<grid, block>>>`` 是 nvcc 的语法扩展，g++ 不认识，必须由 nvcc（或 clang 的 CUDA 前端）驱动整条流水线。
+ 只留 ``-ptx`` 就发布。原因：PTX 要在目标机上现场编成 SASS，首次启动变慢，还要求驱动不落后于编译它的 toolkit。
+ 调试时加了 ``-G`` 却没去掉。原因：``-G`` 关优化并插入调试代码，kernel 会慢一个量级，这时 profile 出来的瓶颈全是假的。

编译选项的实际影响见 :doc:`performance` ；一次编完所有示例用 ``make -C examples`` ，规则在 ``examples/Makefile`` 里。

.. admonition:: 旁注 · cicc 与 LLVM
   :class: aside

   ``nvcc`` 本身不是编译器，而是驱动一串工具的程序：``cudafe++`` 负责把 host 与 device 代码拆开，``cicc`` 编译设备侧代码，``ptxas`` 再把 PTX 汇编成 SASS。其中 ``cicc`` 的前端基于 LLVM，NVIDIA 在它之上定义了一层 NVVM IR（LLVM IR 的子集加扩展）作为优化入口。

   这个选择有实际后果：Clang 对 CUDA 的支持之所以能做得比较完整，是因为两边共享同一套 LLVM 基础设施；NVVM IR 也成了第三方生成 GPU 代码的稳定入口，今天不少 DSL 与 JIT 编译器都是先吐 NVVM IR 或 PTX，再交给驱动。

   所以 ``g++`` 不认识 ``.cu`` 这条边界比看上去窄——真正不能替换的只是 ``<<< >>>`` 这类源码层扩展，中间层其实是开放的。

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

注意：编译CUDA程序时要根据 ``compute capability`` 设置匹配的目标架构（如 RTX 4060 为 ``sm_89``）。架构不匹配时可能出现 ``no kernel image is available for execution on the device``，或者旧架构无法使用新架构专有指令。可以用 ``-arch=native`` 让 nvcc 自动检测本机架构。

**什么时候用**

单文件实验不必上 CMake，一行 ``nvcc`` 更省事。一旦要链接 cuBLAS / CUB、有多个源文件和头文件、或者要让别人在另一台机器上构建，就该用 CMake：``enable_language(CUDA)`` 之后 nvcc 的调用细节（分离 host/device 代码、传递 ``-arch`` 、链接 ``cudart`` ）都由 CMake 负责，比手写命令更不容易漏。示例目录用的是纯 nvcc 的 ``examples/Makefile`` ，两相对照可以看出哪些事情是在手工补 CMake 自动做的那部分。

常见误用：

+ 只写 ``project(cuda_test CXX)`` 而漏了 ``enable_language(CUDA)`` 。原因：``.cu`` 会被当成未知扩展名忽略，最后表现为链接时缺 kernel 符号。
+ 不设 ``CMAKE_CUDA_ARCHITECTURES`` 。原因：CMake 不会替你猜目标 GPU，新版本会报 CMP0104 相关的配置错误，旧行为则落回一个很老的默认架构，运行时 ``no kernel image`` 。
+ 在 ``target_compile_options`` 里手写 ``-arch=sm_89`` ，同时又设了 ``CMAKE_CUDA_ARCHITECTURES`` 。原因：两套架构选项同时下发，实际生效哪一个取决于顺序，出问题时极难判断。
+ 用 ``file(GLOB SRC *.cu)`` 之后新增源文件却不重新 configure。原因：GLOB 只在配置阶段求值一次，CMake 不会因为磁盘上多了文件就自动重跑。

需要链接的库怎么找见 :doc:`libraries` ；``find_package(CUDAToolkit)`` 导出的目标名以 ``CUDA::`` 开头（如 ``CUDA::cublas`` 、``CUDA::cudart`` ）。

CUDA数据类型扩展
````````````````````````````````````````````````

除了常见的 ``float/double/int`` 等数据类型之外，CUDA还支持一些扩展数据类型，如：

+ ``half`` ：定义在 ``cuda_fp16.h`` 头文件中
+ ``nv_bfloat16`` ：定义在 ``cuda_bf16.h`` 头文件中

参考：https://docs.nvidia.com/cuda/cuda-math-api/

**什么时候用**

这些类型不是"更省空间的 float"，而是和 Tensor Core、显存带宽绑在一起的：只有当访存或算力已经被带宽/指令吞吐卡住、且精度容得下误差时才值得换；常规做法是低精度存数据、 ``float`` 累加。

常见误用：

+ 沿用 ``sizeof(float)`` 给半精度缓冲算字节数。原因：``half`` 只有 2 字节，按 4 算会让缓冲区翻倍、步长全错，读出来的是一片错位数据。
+ 直接把 ``__half`` 交给设备侧 ``printf`` 或与 ``float`` 混算。原因：半精度没有可变参数提升，转换要显式写 ``__half2float`` / ``__float2half`` ，否则打印出乱码或凭空多出一串转换指令。
+ 用 ``nv_bfloat16`` 保存需要精度的中间结果。原因：bf16 的尾数只有 7 位（比 fp16 更少），只是动态范围和 ``float`` 一致，大数吃小数会比预期严重得多。

吞吐与精度的对照见 ``examples/19_tensorcore_tf32.cu`` （同一份输入上跑 FP32 / TF32 / FP16）；``half`` 相关的数学函数与 SIMD 指令见 :doc:`examples` 的 CUDA intrinsics 一节，Tensor Core 的用法见 :doc:`advanced` 。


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

**什么时候用**

修饰符回答的是两个"能不能"：这个函数能不能在 kernel 里被调用（看 ``__device__`` ），以及这个变量住在哪块内存（看是 ``__device__`` 、 ``__shared__`` 还是 ``__constant__`` ）。判据很机械——设备侧要调的实现必须带 ``__device__`` ，两侧共用的实现写 ``__host__ __device__`` ，主机侧发起、设备侧执行的写 ``__global__`` 。实在拿不准就先写 ``__host__ __device__`` ，让编译器在两边都检查一遍。

常见误用：

+ 在 ``__device__`` 或 ``__global__`` 里用 ``std::vector`` 、``std::string`` 这类主机设施。原因：设备侧只有 C++ 的一个子集，标准库容器不可用；设备侧输出只有 CUDA 自带的 ``printf`` 。
+ 在 kernel 里给 ``__constant__`` 变量赋值。原因：常量内存对 kernel 只读，内容必须由主机用 ``cudaMemcpyToSymbol`` 写入。
+ 写了 ``__device__`` 函数又从主机调用。原因：它只被编进设备代码，主机侧链接期直接找不到符号，两边都要用得显式写 ``__host__ __device__`` 。
+ 给 kernel 加 ``__host__`` 、写成类的成员函数、或让它带返回值。原因：``__global__`` 与 ``__host__`` 互斥，且 kernel 的调用约定要求返回 ``void`` 、不能是成员函数。

``__shared__`` 与 ``__constant__`` 的物理位置和访问代价见 :doc:`basics` 的内存层次一节；修饰符对生成代码的影响见 :doc:`performance` 。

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

**什么时候用**

kernel 里唯一可靠的"我是谁"就是这几个内置变量：``gridDim`` 与 ``blockDim`` 用来算总量和边界，``blockIdx`` 与 ``threadIdx`` 用来算本线程负责的那一个或多个元素。多维度下要记住 ``x`` 是最内层、相邻线程在 ``x`` 上相邻，索引顺序直接决定访存是否合并。

常见误用：

+ 用 ``x`` 当行、``y`` 当列去索引二维数据。原因：同一个 warp 的线程会跨行跳而不是落在连续地址上，访存不合并，带宽可能掉一半以上（见 :doc:`basics` 的线程组织与索引一节）。
+ 算出 ``i = blockIdx.x * blockDim.x + threadIdx.x`` 就直接访存。原因：grid 是向上取整出来的，末尾会多出一批越界线程，必须 ``if (i < n)`` 挡掉，否则是随机出现的非法访存。
+ 拿 ``threadIdx.x - k`` 的结果当有符号数做循环下界。原因：``threadIdx`` 是无符号的，相减为负会回绕成很大的正数，循环条件恒假或整段跳过。

索引与边界的完整写法见 ``examples/02_vector_add.cu`` ，把线程数与数据规模解耦的写法见 ``examples/13_grid_stride.cu`` 。

访存与编译提示修饰符
````````````````````````````````````````````````

这些修饰符不改变语义，只是给编译器更多信息，但用对了对生成的代码影响很大：

+ ``__restrict__`` ：声明指针之间不重叠（类似 C 的 ``restrict``），编译器才敢合并访存、提前加载。把 kernel 参数写成 ``const float* __restrict__ in`` 是零成本的优化
+ ``__ldg`` ：强制走只读数据缓存，效果等同于对 ``const __restrict__`` 指针的自动优化，旧代码里常见
+ ``__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)`` ：约束寄存器和 shared memory 用量，保证指定数量的 block 能同时驻留；``minBlocks`` 给得越大，编译器越倾向压缩寄存器
+ ``__align__(n)`` / ``alignas(n)`` ：指定对齐，``float4`` 、 ``double2`` 这类向量化访存很依赖它
+ ``__forceinline__`` ：强制内联，用于频繁调用的小 ``__device__`` 函数

.. code-block:: cuda

    __global__ void __launch_bounds__(256, 6)
    saxpy(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            y[i] = a * x[i] + y[i];
        }
    }

**什么时候用**

判据是"先 profile、再动手"：这几条都不改变语义，只是在"编译器愿不愿意做优化"之间选边。``__restrict__`` 判断成本最低，只要指针确实不重叠就该加；``__launch_bounds__`` 等 ``-Xptxas -v`` 显示寄存器用量把 occupancy 卡住了再加；``__align__`` 只在你手动切分指针、准备做向量化访存时才需要。

常见误用：

+ 给可能别名的指针（同一块内存从两个参数传进来）也加 ``__restrict__`` 。原因：这是对编译器的承诺，承诺为假时它会合法地重排、合并读写，于是 ``-O0`` 下正确、 ``-O2`` 下算错。
+ 把 ``__launch_bounds__`` 的第二个参数（每 SM 最少驻留 block 数）往大里写。原因：编译器为了达标会压低寄存器用量，溢出到本地内存，访存代价远高于多占几个寄存器。
+ 以为手动加 ``__ldg`` 就能提速。原因：现代 nvcc 对 ``const __restrict__`` 指针已经自动走只读路径，手写通常没有额外收益——它补的是信息，不是更强的缓存策略。
+ 把 ``float4`` 指针指向手动偏移过的地址。原因：向量类型要求 16 字节对齐，偏移量不是 16 的倍数会得到 ``misaligned address`` 或悄悄退化成多次标量访问（见 :doc:`memory_management` 的对齐、超额分配与 OOM 一节）。

实测收益见 :doc:`performance` 的访存优化与 shared memory 两节；``examples/13_grid_stride.cu`` 用 ``__restrict__`` 加 ``float4`` 把带宽推到峰值附近，``examples/06_matmul_tiled.cu`` 是 ``__shared__`` 分块的标准写法。

设备管理API
````````````````````````````````````````````````

.. code-block:: c++

    __host__            cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int device)
    __host__ __device__ cudaError_t cudaGetDeviceCount (int* count)
    __host__ __device__ cudaError_t cudaGetDevice(int* device)
    __host__            cudaError_t cudaSetDevice(int device)
    __host__ __device__ cudaError_t cudaDeviceSynchronize(void)
    __host__            cudaError_t cudaDeviceReset(void)

**什么时候用**

单卡、单线程的程序可以一次都不调这些函数：首次调用任何 runtime API 时会隐式初始化，并落在 0 号卡上。需要动手的是三种情况：

+ **多卡**：每块卡上的对象（显存、stream、event、module）都必须在"那块卡是当前设备"时创建，所以进入另一块卡的地盘前要先 ``cudaSetDevice``
+ **多线程**：当前设备是 **主机线程局部** 的状态。父线程设过的卡，新建的线程继承不到，线程池里的 worker 第一次用 GPU 时必须自己 ``cudaSetDevice`` ，否则整批线程会一起挤在默认设备上
+ **按卡特性定参数**：SM 数、显存大小、compute capability 只能用 ``cudaGetDeviceProperties`` 在运行时读，写死到代码里换台机器就失配

``cudaDeviceSynchronize`` 与 ``cudaDeviceReset`` 的用途完全不同：前者是"等整设备上所有流干完"，性能敏感路径上应尽量避免（见 :doc:`async` ）；后者销毁上下文，之后所有指针、stream、event 一并失效，只在进程收尾或要在同一进程内重置 GPU 状态时用。

常见误用：

+ 线程池里的线程直接 ``cudaMalloc`` 却不先 ``cudaSetDevice`` 。原因：当前设备是线程局部状态，新线程从"未设置"重新开始，runtime 会把它落到默认设备，于是所有线程抢同一张卡。
+ ``cudaDeviceReset`` 之后继续用旧的指针或 stream。原因：reset 销毁了整个上下文，上下文里的资源全部失效，后续调用返回错误、解引用则直接崩。
+ 把 A 卡分配的指针拿到 B 卡上用。原因：显存指针绑定在分配它的设备上，没开 peer access 时是非法访问；UVA 下"能跑"但走的是 PCIe 慢路径（见 :doc:`advanced` 的多 GPU 编程一节）。
+ 把 ``cudaGetDeviceProperties`` 读到的 ``multiProcessorCount`` 抄成常量去算 grid。原因：SM 数随型号变化（本机 RTX 4060 Laptop 是 24），换卡后 occupancy 直接减半，grid 尺寸应当在运行时按读到的值算。

设备属性的完整打印见 ``examples/01_hello.cu`` ，多卡枚举与跨卡 ``cudaSetDevice`` 的用法见 ``examples/20_multi_gpu.cu`` 。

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
    __host__            cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream)
    __host__            cudaError_t cudaMallocHost(void** ptr, size_t size)
    __host__            cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int  flags)
    //memcpy
    __host__            cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
    __host__ __device__ cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = 0)
    __host__            cudaError_t cudaMemPrefetchAsync(const void* devPtr, size_t count, int  dstDevice, cudaStream_t stream = 0)
    __host__            cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice)
    //free
    __host__ __device__ cudaError_t cudaFree(void* devPtr)
    __host__            cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream)
    __host__            cudaError_t cudaFreeHost(void* ptr)

注意：``cudaMemcpyAsync`` 只有在主机端指针是 page-locked 内存（用 ``cudaMallocHost`` 或 ``cudaHostAlloc`` 分配）时才是真正异步的；要与 kernel 计算重叠，还需要使用非默认 stream。``cudaMemcpyDefault`` 则可以通过统一虚拟地址自动判断拷贝方向。

**典型用法**

一次完整的"分配 → 拷贝 → 计算 → 回收"：

.. code-block:: cuda

    float* d_a = nullptr;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_a, bytes));                  // 申请设备内存
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    kernel<<<grid, block>>>(d_a, n);
    CUDA_CHECK(cudaGetLastError());                       // launch 是异步的，先查启动错误
    CUDA_CHECK(cudaMemcpy(h_a, d_a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_a));

几种分配方式的区别：

.. list-table::
   :header-rows: 1

   * - 接口
     - 位置
     - 特点
     - 典型用途
   * - ``cudaMalloc``
     - 显存
     - 常规设备内存
     - 绝大多数场景
   * - ``cudaMallocHost`` / ``cudaHostAlloc``
     - 主机内存
     - page-locked，不可换出；分配开销大
     - 让 ``cudaMemcpyAsync`` 真正异步，才能和计算重叠
   * - ``cudaMallocManaged``
     - 统一内存
     - 主机和设备共用同一指针，由驱动按需迁移
     - 原型开发、数据规模不确定；可用 ``cudaMemPrefetchAsync`` 预取
   * - ``cudaMallocAsync``
     - 显存
     - 基于内存池，分配/释放走 stream
     - 频繁分配释放、多 stream 场景

统一内存的典型用法：主机端初始化后 kernel 直接使用同一个指针，不需要显式拷贝。

.. code-block:: cuda

    float* data = nullptr;
    CUDA_CHECK(cudaMallocManaged(&data, bytes));
    // 主机端直接读写，kernel 也直接用同一个指针
    kernel<<<grid, block>>>(data, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(data));   // cudaFree 会同步，确保没有未完成的访问

代价是首次访问时可能触发页迁移，性能不如显式拷贝可控；对性能敏感的场景仍然优先 ``cudaMalloc`` + ``cudaMemcpy`` 。

这张表只是接口层面的选择，几种分配方式的实际代价、预取与建议（``cudaMemPrefetchAsync`` / ``cudaMemAdvise`` ）、内存池的回收策略以及对齐与 OOM 的处理见 :doc:`memory_management` 。

.. admonition:: 旁注 · 两种"新"接口的来历
   :class: aside

   表里这两种分配方式都不是一开始就有的。统一内存在 CUDA 6（2014 年）引入，当时设备端还不能在缺页时自己取数据，主机与设备之间必须先整体同步才能启动 kernel；之后驱动才支持按页迁移，``cudaMemPrefetchAsync`` 与 ``cudaMemAdvise`` 这类提示接口也是在那之后补上的。

   ``cudaMallocAsync`` 更晚，思路来自流序分配器（stream-ordered allocator）：把分配与释放也当成流上的一条命令，于是分配不必再和设备同步。这正好对上本章点名的那类问题——在热循环里反复 ``cudaMalloc`` 与 ``cudaFree`` 会拖出设备级停顿。

   两者的动机不同：统一内存是为了少写代码，流序分配是为了少停顿。这就是下一节两条判据的由来。

**什么时候用 / 怎么选**

判据只有两条：这块缓冲会不会成为瓶颈，以及谁需要访问它。

+ 只在 GPU 上用、访问模式固定 → ``cudaMalloc`` ，绝大多数数组属于这一类
+ 主机缓冲要参与异步拷贝 → ``cudaMallocHost`` / ``cudaHostAlloc`` ，启动时分配一次、长期复用
+ 数据结构复杂、开发期想先跑通、规模不确定 → ``cudaMallocManaged`` ，把"漏一次拷贝"这类 bug 从代码里消掉
+ 热循环里反复申请释放 → ``cudaMallocAsync`` ，按 stream 从池里切分，避开设备级同步与碎片
+ 二维数组或图像 → ``cudaMallocPitch`` ，保证每行起始地址对齐

但先提醒一句：真正决定性能的是"少搬几次"，不是"用哪个 malloc"。分配方式选错最多让你损失重叠的机会，搬运量选错则是白花带宽。

常见误用：

+ 用 ``std::vector::data()`` 配 ``cudaMemcpyAsync`` 。原因：pageable 内存不能直接 DMA，驱动会偷偷中转并卡住主机，异步语义丢失，多流流水线一条都重叠不起来（见 :doc:`memory_management` 的 page-locked 主机内存一节）。
+ 在 A 流用 ``cudaMallocAsync`` 分配、立刻拿到 B 流上用。原因：池的分配与回收都按 stream 顺序生效，跨流复用之前必须用 ``cudaStreamWaitEvent`` 建立顺序，否则偶发读到已被回收的块。
+ 调用 ``cudaMemcpyToSymbol`` 时传 ``&symbol`` 。原因：这个接口要的是符号变量本身而不是它的地址（与 ``cudaMemcpy`` 相反），写错要么返回 ``invalid argument`` ，要么把数据拷到别处。
+ ``cudaMemcpy`` 的 ``kind`` 写反（该 D2H 却写 H2D）。原因：``kind`` 只决定搬运方向，指针类型不做校验，于是不报错、主机侧数据根本没更新；有条件就用 ``cudaMemcpyDefault`` 让统一虚拟地址自动判断。
+ 在热循环里 ``cudaFree`` 再 ``cudaMalloc`` 。原因：传统实现的两个调用都会做设备级同步并可能触发碎片整理，每轮多出毫秒级停顿，频繁申请释放应该换内存池（见 :doc:`memory_management` 的内存池一节）。

可运行版本：page-locked 缓冲与重叠效果见 ``examples/04_streams_pipeline.cu`` ，统一内存的页错误、``cudaMemPrefetchAsync`` 与 ``cudaMemAdvise`` 见 ``examples/24_unified_memory.cu`` ，内存池的分配开销见 ``examples/25_malloc_async.cu`` 。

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

**什么时候用**

event 只有两个用途，判据也随之分两条。要 **计时** ，也就是测某段所在的流花了多久：用默认创建方式的 event 配 ``cudaEventElapsedTime`` ，它的分辨率约 0.5 µs，所以短 kernel 必须循环多次取平均。要 **传顺序** ，也就是让 B 流等 A 流的某个位置：用 ``cudaEventCreateWithFlags`` 加 ``cudaEventDisableTiming`` ，更轻量，也不该去读它的时间。

常见误用：

+ 没 ``cudaEventSynchronize`` 就读 ``cudaEventElapsedTime`` 。原因：event 记录在流里，未完成时读到的时间戳不是最终值，耗时偏小且每次都不一样。
+ 给一个几微秒的 kernel 只计一次时。原因：事件本身有约 0.5 µs 分辨率，再加首次 launch 与缓存未命中的开销，测出来的数比 kernel 本身还大，必须先预热再取平均（见 :doc:`performance` 的程序耗时统计一节）。
+ 用 ``cudaEventQuery`` 轮询等结果。原因：它是非阻塞查询，轮询会空转占满一个 CPU 核；等待要用 ``cudaEventSynchronize`` 。
+ 创建了 event 却从不 ``cudaEventDestroy`` 。原因：event 是驱动对象，不会随 stream 销毁自动回收，长跑程序会缓慢泄漏。

计时的标准写法和"用 event 建立跨流依赖"的用法见 :doc:`async` ，可运行版本是 ``examples/03_event_timing.cu`` 与 ``examples/21_stream_priority.cu`` 。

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

**什么时候用**

只有"需要两件事同时发生"时才建流。CUDA 明确列出四类可以真正并发的活动：**主机端计算**、**设备端的 kernel 执行**、**主机与设备之间的数据拷贝**、**设备内部与设备之间的拷贝**。能从中挑出两件分别放进不同流，才有收益；把同一个 kernel 拆到多条流上不会更快——它本来就占满 SM。流数也不必多，够覆盖"能同时驻留的拷贝数 + 让 SM 饱和的 block 数"就行（本机 4 条足够，见 :doc:`async` 的多流流水线一节）。

写的时候必须记住默认流的隐式同步：没有显式指定 stream 的操作都进 legacy 默认流，而默认流与 **所有其他流** 之间互相等待。只要有一条操作落在默认流上，多流就白建了。三种解法：创建流时加 ``cudaStreamNonBlocking`` 、编译时加 ``--default-stream per-thread`` 、或在 include 之前定义 ``CUDA_API_PER_THREAD_DEFAULT_STREAM`` （后两者的差别见 :doc:`async` 的 stream 语义一节）。

常见误用：

+ 建了 4 条流，拷贝却还在用 ``cudaMemcpy`` 。原因：同步版拷贝会阻塞主机并等前面所有工作，它一个人就把时间线拉直了，用 ``cudaMemcpyAsync`` 配 page-locked 内存才有重叠。
+ 用 ``cudaStreamCreate`` 建的流与默认流混用。原因：legacy 默认流与所有流之间有隐式同步，两边的任务永远首尾相接；库代码里应当用 ``cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`` 。
+ 以为 ``cudaStreamWaitEvent`` 会阻塞主机。原因：它只在流之间建立顺序，主机照常往下跑，后面立刻去读结果会读到旧数据。
+ 多个主机线程往同一条 stream 提交。原因：stream 只保证内部按提交顺序执行，不保证多个提交者之间的先后，结果会偶发错；惯例是一个线程管一条（或一组）流。
+ 在 stream capture 期间调用同步 API 或同步拷贝。原因：capture 要把调用录成图而不是真的执行，``cudaStreamSynchronize`` 这类同步操作会让 capture 直接失败，需要拷贝就用 ``cudaMemcpyAsync`` （见 :doc:`async` 的 CUDA Graph 一节）。

流水线能拿到多少收益、瓶颈在哪见 :doc:`async` ；可运行版本是 ``examples/04_streams_pipeline.cu`` 、``examples/21_stream_priority.cu`` 和 ``examples/17_cuda_graph.cu`` 。

.. admonition:: 旁注 · 默认流是个历史包袱
   :class: aside

   legacy 默认流那种"与所有其他流互相等待"的行为不是设计偏好，而是早年为了降低入门门槛：多流那时还不常用，让默认流表现得像一条全局顺序的通道，只写单流代码的程序就不必操心同步。等到多流成为常规写法，这条规则反过来成了障碍。

   CUDA 7（2015 年）给出了 per-thread default stream：每个主机线程拥有自己的默认流，彼此之间不再隐式同步。它必须通过编译选项或宏显式启用，因为改变默认语义会让依赖旧行为的代码悄悄失效，比如把默认流当全局栅栏用的库。

   所以上面那三种解法里，``cudaStreamNonBlocking`` 是局部修补，后两种是全局改。选哪条，取决于你能否假定整份代码都愿意改。

错误处理API
````````````````````````````````````````````````

.. code-block:: c++

    typedef enum cudaError cudaError_t; // cudaSuccess 表示成功
    __host__ cudaError_t cudaGetLastError(void);
    __host__ cudaError_t cudaPeekAtLastError(void);
    __host__ const char* cudaGetErrorString(cudaError_t error);
    __host__ const char* cudaGetErrorName(cudaError_t error);

CUDA runtime API 通过返回值报告错误，但 kernel launch 是异步的，launch 语句本身返回 ``void``，需要用 ``cudaGetLastError()`` 检查启动错误；kernel 执行期间的错误要到后续同步（如 ``cudaDeviceSynchronize``）时才会返回。推荐用宏统一检查：

.. code-block:: c++

    #include <cstdlib>
    #include <format>
    #include <iostream>

    #include <cuda_runtime.h>

    #define CUDA_CHECK(call)                                                    \
        do {                                                                    \
            cudaError_t err = (call);                                           \
            if (err != cudaSuccess) {                                           \
                std::cerr << std::format("CUDA error at {}:{}: {}\n",           \
                                         __FILE__, __LINE__,                    \
                                         cudaGetErrorString(err));              \
                std::exit(EXIT_FAILURE);                                        \
            }                                                                   \
        } while (0)

    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    my_kernel<<<grid, block>>>(d_a, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

**常见错误**

.. list-table::
   :header-rows: 1

   * - 错误
     - 常见原因
   * - ``invalid configuration argument``
     - block 线程数超过 1024、``blockDim`` 为 0、grid 维度过大、动态 shared memory 超过限额
   * - ``invalid device function``
     - 编译的架构与运行设备不匹配
   * - ``no kernel image is available for execution on the device``
     - fatbin 里没有匹配当前设备的 SASS 或 PTX
   * - ``an illegal memory access was encountered``
     - 越界访问、使用已释放的指针；往往到 kernel 之后的第一次同步才报出来
   * - ``unspecified launch failure``
     - kernel 内部崩溃（越界、除零、断言失败），错误被推迟到下一次同步
   * - ``out of memory``
     - 显存不足，注意泄漏和过大的中间缓冲

**定位流程**

+ 先设环境变量 ``CUDA_LAUNCH_BLOCKING=1`` 让 kernel 同步执行，把异步错误定位到具体哪一次 launch
+ 再用 ``compute-sanitizer --tool memcheck ./app`` 查越界和非法访问，``--tool racecheck`` 查 shared memory 竞态，``--tool initcheck`` 查未初始化读取
+ 性能问题不要用 sanitizer（会拖慢几个数量级），直接上 ``ncu`` （见 :doc:`performance`）

**什么时候用**

判据是"这次调用会不会失败、失败了我要不要立刻知道"。所有返回 ``cudaError_t`` 的 API 都该检查，漏掉一个就多一次静默的错误结果；kernel launch 是特例，它返回 ``void`` ，必须自己 ``cudaGetLastError()`` 。再往下要分清错误发生在哪一层：**启动参数错** （如 ``invalid configuration argument`` ）在 launch 当场返回；**执行期错误** （非法访存、崩溃）被记在上下文里，要等下一次同步或下一个无关 API 才浮出来。调试期再叠两件工具——``CUDA_LAUNCH_BLOCKING=1`` 把异步错误钉到具体那次 launch，``compute-sanitizer`` 找越界与竞态；生产路径上不要留 ``CUDA_LAUNCH_BLOCKING`` （见本章环境变量一节）。

常见误用：

+ 只查 launch 不查同步。原因：执行期错误是粘滞的，要等后续的同步点才返回，报错位置和真正出错的 kernel 能差好几屏，于是去改一个无辜的函数。
+ 既不调 ``cudaGetLastError`` 也不看返回值。原因：粘滞错误（如非法访存）在显式清除之前会一直复现，后续每个 API 都返回同一个错误码，很容易误判成新问题。
+ 在性能敏感的循环里用 ``cudaDeviceSynchronize`` 当"保险"。原因：它等整设备上的所有流，多流重叠全部失效；只想检查启动错误的话 ``cudaGetLastError`` 就够了（见 :doc:`async` ）。
+ 用 sanitizer 查"为什么慢"。原因：它会让程序慢几个数量级，时间全是插桩开销，性能问题应该交给 ``ncu`` / ``nsys`` （见 :doc:`performance` 的性能分析工具一节）。
+ 只打印 ``cudaGetErrorString`` 就收工。原因：字符串只告诉你错误类别（非法访存），不告诉你在哪一行；定位要靠 ``CUDA_LAUNCH_BLOCKING`` 加 ``compute-sanitizer`` 的组合。

统一检查宏的实现在 ``examples/common.cuh`` （``CUDA_CHECK`` / ``CUDA_CHECK_LAST``），``examples/`` 下的所有示例都用它。

CUDA环境变量
````````````````````````````````````````````````

常用的环境变量：

+ ``CUDA_VISIBLE_DEVICES``：用于设置环境中可用的CUDA设备
+ ``CUDA_LAUNCH_BLOCKING``：用于设置CUDA程序同步执行

其他环境变量参考相应文档 [#cuda_env]_。

.. [#cuda_env] https://docs.nvidia.com/cuda/cuda-c-programming-guide/#env-vars

**什么时候用**

这些开关适合在命令行临时加一次，不适合写进程序或长期挂在环境里。判据是：**隔离与排错用环境变量，性能与正确性不该依赖环境变量**。CI 或容器里用 ``CUDA_VISIBLE_DEVICES`` 把卡分给不同进程；排错时临时 ``CUDA_LAUNCH_BLOCKING=1`` ；要保证卡号和 ``nvidia-smi`` 一致就设 ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` 。

常见误用：

+ 为了"稳定"长期开着 ``CUDA_LAUNCH_BLOCKING=1`` 。原因：它让每次 launch 都同步，异步拷贝与多流重叠全部消失，性能会断崖式下降，这个变量只该在定位错误时出现。
+ 按 ``nvidia-smi`` 的编号设 ``CUDA_VISIBLE_DEVICES`` 却发现选错了卡。原因：CUDA 默认按性能排序（FASTEST_FIRST）枚举设备，未必等于 PCI 顺序；设 ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` 才能和 ``nvidia-smi`` 对齐。
+ 以为 ``CUDA_VISIBLE_DEVICES`` 能限制显存占用。原因：它只做可见性过滤并重排编号，不限制任何资源；限显存要用 MIG 或 MPS 配额。
+ 计时前不预热就抱怨"第一次 kernel 特别慢"。原因：CUDA 12 起模块默认懒加载，首次 launch 才真正加载并 JIT，之后才进入稳定状态（预热为什么必要见 :doc:`performance` 的程序耗时统计一节）。

与 ``nvidia-smi`` 的对照、以及安装时要设的 ``PATH`` / ``LD_LIBRARY_PATH`` 见 :doc:`intro` ；多进程多卡隔离的实践见 :doc:`advanced` 的多 GPU 编程一节。

NVCC
--------

列出支持的代码生成选项：

.. code-block:: bash

    nvcc -arch-ls -code-ls

典型输出如下（不同 CUDA 版本支持列表不同）：

.. code-block:: bash

    arch=compute_75,code=sm_75
    arch=compute_80,code=sm_80
    arch=compute_86,code=sm_86
    arch=compute_89,code=sm_89
    arch=compute_90,code=sm_90
    arch=compute_100,code=sm_100
    arch=compute_120,code=sm_120

常用编译选项：

.. code-block:: bash

    nvcc -O2 -std=c++17 -arch=sm_89 main.cu -o main          # 指定目标架构
    nvcc -O2 -arch=native main.cu -o main                     # 自动检测本机架构
    nvcc -ptx -arch=sm_89 main.cu -o main.ptx                 # 只生成 PTX
    nvcc -cubin -arch=sm_89 main.cu -o main.cubin             # 只生成 cubin
    nvcc -keep -arch=sm_89 main.cu -o main                    # 保留中间产物
    nvcc -lineinfo -arch=sm_89 main.cu -o main                # 带行号信息，便于 ncu/nsys 定位
    nvcc -Xptxas -v -arch=sm_89 main.cu -o main               # 打印寄存器与 shared memory 用量
    nvcc --default-stream per-thread main.cu -o main          # 每个线程一个默认流，避免隐式同步
    nvcc -rdc=true -arch=sm_89 main.cu -o main                # 可重定位设备代码，动态并行需要
    nvcc -G -arch=sm_89 main.cu -o main                       # 生成 device 端调试代码（影响性能）
    nvcc -Xcompiler -fPIC -shared -arch=sm_89 kernel.cu -o libkernel.so

多架构发布可以用 ``-gencode`` 同时打包 PTX 和多个 cubin 到 fatbin：

.. code-block:: bash

    nvcc -gencode=arch=compute_89,code=sm_89 \
         -gencode=arch=compute_90,code=sm_90 \
         -gencode=arch=compute_89,code=compute_89 \
         main.cu -o main

在 CMake 中可通过 ``set(CMAKE_CUDA_ARCHITECTURES 89)`` 指定架构；查看生成的 SASS 可以使用 ``cuobjdump -sass main``。

参考文档：

+ https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/

下一步
----------

这一章是"查"的章节，不是"读"的章节：把设备、内存、流三节过一遍，就够看懂后面所有示例的主机侧代码。

下一步读 :doc:`examples` ：三个由浅入深的完整程序，每一个都会把这里讲过的分配、拷贝、启动、校验串起来跑一遍。真正把 API 用到极致（内存池、统一内存、跨流依赖）的写法在后面：显存管理见 :doc:`memory_management` ，异步执行与 CUDA Graph 见 :doc:`async` 。
