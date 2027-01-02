附录
====================

本附录收录常用库速查与外部参考资料，供查阅使用，不属于正文必读内容。

常用库速查
----------------------------------------

cuDNN
````````````````````````````````````````````````````````````````

基本概念：

+ ``cudnn handle``：create/destroy，通常每个线程一个
+ ``tensor descriptor``：描述张量的维度、步长和数据类型，支持 3D、4D、5D、XYWZ 等
+ ``convolution/matmul descriptor``：描述算子参数
+ ``engine`` 与 ``execution plan``：后端为具体算子选择的执行实现

3D tensor 的 layout 为 BMN，B 为 batch size，b=1 时即 GEMM 操作。

4D tensor 的常用 layout 有 NCHW、NHWC、CHWN。

5D tensor 的常用 layout 有 NCDHW、NDHWC、CDHWN。

卷积：cuDNN 支持 NCHW、NHWC、NC/32HW32 等 layout。

matmul：使用 3 维 tensor（BMN），常见 layout 有：

+ Packed Row-major：dim ``[B,M,N]``，stride ``[MN, N, 1]``
+ Packed Column-major：dim ``[B,M,N]``，stride ``[MN, 1, M]``

Tensor Core 算子：卷积、RNN、Multi-Head Attention。

使用 Tensor Core 的一些注意点：

+ 避免大 padding 和大 filter 的组合，确保卷积操作符合 Tensor Core 的要求
+ 尽量把输入和 filter 转换为 NHWC，并把 channel 和 batch 补齐到 8 的倍数
+ 用户提供的 tensor、workspace 和 reserve space 需要按 128-bit 边界对齐，1024-bit 对齐可能获得更好的性能

精度：

FP16 数据下，Tensor Core 以 FP16 作为输入和输出，可以用 FP16 或 FP32 累加。如果最终需要 FP16 输出，会先以更高精度累加再转换，以减少精度损失。

Graph API：

cuDNN 的 Graph API 分为 frontend 和 backend：

#. `cuDNN frontend <https://github.com/NVIDIA/cudnn-frontend>`_：偏 C++ 的高层封装，推荐新代码使用
#. `cuDNN backend <https://docs.nvidia.com/deeplearning/cudnn/api/index.html#cudnn-backend-api>`_：底层 C API
#. `New features and application from cuDNN V8 <https://medium.com/@billchenxi/cudnn-v8-2020-4-8-gtc-5a86365d33c3>`_

重要概念：

+ ``operation`` 和 ``operation graph``
+ ``engine`` 和 ``engine config``
+ ``Heuristics`` 启发式搜索：给出针对给定 operation graph 的 engine config 列表，并按预期性能从高到低排序

cuDNN 文档：

+ https://docs.nvidia.com/deeplearning/cudnn/developer-guide/index.html
+ https://medium.com/@rohitdwivedula/minimal-cudnn-c-hello-world-example
+ https://github.com/tbennun/cudnn-training
+ https://pypi.org/project/cudnn-python-wrappers/
+ https://developer.nvidia.com/blog/cuda-graphs/
+ https://nvidia.github.io/cudnn-frontend/

.. admonition:: cuDNN 出现之前
   :class: aside

   cuDNN 在 2014 年发布，是 NVIDIA 第一个专为深度学习做的库，在此之前卷积这类算子要靠各框架各写一份实现。它把卷积抽象成"描述符 + 执行计划"：用户给出张量形状、布局、数据类型，库负责挑一个实现——本页那些 descriptor、engine、heuristics 概念的由来就在这里。后面 Graph API 做的事只是把这一步做得更细，把融合也纳入选择范围。

   它的位置很关键：2016 年 PyTorch 发布时，卷积、RNN、attention 这些算子基本都直接落在 cuDNN 上（矩阵乘走 cuBLAS、多卡通信走 NCCL）。所以"框架换个版本就变快"的现象里，有一部分其实是 cuDNN 换了自己内部的实现。

   部署侧是另一条线：TensorRT 面向推理做图优化与低精度量化，把训练期的通用性换成推理期的确定性。理解这条分工——训练靠 cuDNN、推理靠 TensorRT——比记住某个 API 的参数更有用。

cuBLAS
````````````````````````````````````````````````````````````````

文档：https://docs.nvidia.com/cuda/cublas

常用接口 ``cublasSgemm``：

.. code-block:: cuda

    cublasStatus_t cublasSgemm(cublasHandle_t handle,
                            cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k,
                            const float *alpha,
                            const float *A, int lda,
                            const float *B, int ldb,
                            const float *beta,
                            float *C, int ldc)

调用顺序一般为：``cublasCreate(&handle)`` → 准备设备端矩阵和标量参数 → 调用 ``cublasSgemm`` 等接口（配合 CUDA event 计时）→ ``cublasDestroy(handle)``。

注意：cuBLAS 中存储矩阵时用的是列主序（Column-major）格式。如果从 C++ 调用此接口时存储矩阵的数组是行主序，那么按常规 m、n、k 传入参数时，计算出来的是 C 的转置。行主序矩阵乘 ``C(m×n) = A(m×k) * B(k×n)`` 通常通过交换 A、B 并交换 m、n 来调用：

.. code-block:: cuda

    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                n, m, k,              // m、n 互换
                &alpha,
                d_B, n,               // A、B 互换，leading dimension 分别为 n、k
                d_A, k,
                &beta,
                d_C, n);

cuSparse
````````````````````````````````````````````````````````````````

cuSPARSE 负责"矩阵里大部分是零"的那一类线性代数：SpMV、SpMM、SpGEMM、稀疏三角求解、格式转换。典型流程：``cusparseCreate`` 创建 handle → 创建稀疏矩阵描述符并设置格式、维度和指针 → 准备 ``values`` / ``colInd`` / ``rowPtr`` 三个数组 → 调用具体算子 → 释放资源。

自己写这类算子的难点不在乘法本身，而在格式与负载：同一份矩阵换一种存储顺序就能差几倍，行长度不均会让一个 warp 里大半 lane 空转，索引宽度的选择还会决定能不能寻址到后面的行。库能替你做的是 kernel 选择，做不到的是替你选格式——所以下面先讲分工，再讲格式。

文档：https://docs.nvidia.com/cuda/cusparse/

什么时候用：与 cuBLAS 的分工

+ 先算非零率。九成以上非零时直接用 cuBLAS 的稠密接口，稀疏 kernel 省下的访存抵不过逐行索引与不规则访存的开销
+ 非零率在百分之一以下时，cuSPARSE 的 SpMV 才稳定赢
+ 中间地带（百分之一到百分之十）只能实测，两者常常接近，选实现简单的那个
+ 按形状选算子：稀疏 × 向量 → SpMV；稀疏 × 稠密矩阵 → SpMM；稀疏 × 稀疏 → SpGEMM（后者要调两次，第一次问 workspace）
+ 迭代求解器里 SpMV 会被调用上万次，此时格式与 workspace 复用比任何微优化都重要；只调一次的场合优先算转换成本
+ 需要分解时，稀疏侧走 cuSPARSE 的稀疏三角求解，完整分解（LU / QR / SVD / 特征值）在 cuSOLVER 的稀疏接口里，稠密矩阵的同类操作在 cuSOLVER 的稠密接口里

格式怎么选：这一项比选哪个算子更决定性能

+ CSR：行内非零数比较均匀时的默认选择，SpMV 最常用；行长度方差大时慢在最短的那批行上
+ ELL / HYB：每行非零数接近常数时最好，代价是 padding 到最大行长度
+ BSR：非零呈块状（有限元、分块稠密子块），把索引开销摊到整个块上
+ COO：只适合构造阶段，做乘法前一般要转成 CSR

几个坑

+ 格式转换本身就是一次完整的读写（``cusparseXcoo2csr`` 、``cusparseXcsr2bsr`` 这类函数）。若这份矩阵只做一次乘法，转换成本可能超过乘法——先算"转换 + 乘法"的总账
+ 索引宽度有 32 位与 64 位两套（``cusparseCreateCsr`` 的 ``csrRowOffsetsType`` / ``csrColIndType`` 参数），传错宽度不报错，只会读到错位的索引
+ 对称、三角结构要用对应接口；把对称矩阵按完整矩阵存两份，等于凭空多一倍流量
+ 非零结构会随时间变化时（图在增删边、网格在自适应加密），每次重建 CSR 的代价往往超过乘法本身：这类场景要么固定结构、只更新 ``values`` ，要么回到分块稠密表示
+ 与 cuBLAS 一样，handle 与 stream 要显式绑定，不绑定就落在默认流上，与自己的多流设计打架
+ SpMV 属于访存受限且访存不规则的一类，实测有效带宽明显低于峰值是正常现象；拿峰值带宽当基准，会把正常实现误判成慢

一个反例：一份九成稠密的矩阵用 CSR 做 SpMV，通常比直接 ``cublasSgemv`` 慢——稀疏格式省的是访存字节，代价是每行都要解引用索引、每次都跳不规则地址。稀疏库的适用面比"矩阵里有零"这个字面条件窄得多。

Thrust
````````````````````````````````````````````````````````````````

Thrust 是一个基于 CUDA 的类似 C++ STL 的库，封装了各种常用的容器和算法，可以用接近 STL 的写法快速编写并行程序。

+ https://github.com/NVIDIA/thrust
+ https://thrust.github.io/
+ https://www.shuzhiduo.com/A/kmzLNoBY5G/
+ https://blog.csdn.net/Megvii_tech/article/details/122053556

.. admonition:: Thrust 的来历与合流
   :class: aside

   Thrust 起初是开源的独立项目，作者是 Jared Hoberock 与 Nathan Bell，目标是让 GPU 上的并行算法写起来像 STL；后来它被吸收进 CUDA Toolkit，从第三方库变成官方组件。这一步让它在教学和原型阶段几乎零成本可用，也解释了本页链接里为什么既有仓库地址、又有独立的教程站。

   更大的变化发生在它和 CUB 相遇之后。CUB 由 NVIDIA Research 的 Duane Merrill 开发，block 级与 warp 级原语做得比 Thrust 当时的实现更扎实；两边合并底层之后，Thrust 的设备端算法开始直接落在 CUB 上，再连同 libcu++ 一起被组织成 CCCL 维护。

   查资料时值得记住这个关系：先确认 CCCL 的版本，再去看单个库的接口，不然容易照着几年前的示例写。

参考资料
----------------------------------------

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
