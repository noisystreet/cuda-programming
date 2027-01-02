CUDA 编程实战
=================

CUDA 开发环境、执行模型、入门示例、并行模式、API 与 NVCC、内存管理、内存模型与同步原语、异步执行与并发、性能优化、常用库实战、多卡编程与进阶主题；附录收录常用库速查与外部参考资料。配套可编译运行的示例位于仓库根目录的 ``examples/`` 下。

阅读顺序按"先建概念、再动手、最后看机制"安排：第 1~2 章把环境和执行模型讲清楚，第 3 章把 API、工具链和编译选项摊开（边写边查），第 4~5 章直接写 kernel（从向量加法到分块、归约、原子），第 6 章起系统展开内存、同步、异步与性能，第 10~11 章进入库与综合实战，第 12~13 章进入多卡和硬件细节。

.. toctree::
   :maxdepth: 2
   :numbered:
   :caption: 目录

   intro
   basics
   api
   examples
   patterns
   memory_management
   memory_model
   async
   performance
   libraries
   capstone
   multi_gpu
   advanced
   appendix
