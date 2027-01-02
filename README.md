# CUDA 编程实战

CUDA 开发环境、执行模型、API、NVCC、内存管理、异步执行与并发、示例、性能优化、常用库与多 GPU 编程实践。

在线文档：<https://noisystreet.github.io/cuda-programming/>

## 章节

| 文件 | 内容 |
|------|------|
| `source/intro.rst` | 简介、CUDA 软件栈、Linux/Windows 环境配置与验证 |
| `source/basics.rst` | GPU 硬件结构（SM/内存层次）、执行模型（grid/block/warp）、线程索引与 occupancy |
| `source/examples.rst` | 入门示例：向量加法、访存带宽与向量化、launch 开销 |
| `source/patterns.rst` | 并行模式：分块矩阵乘、归约、跨块同步、原子操作、warp 级原语 |
| `source/api.rst` | Runtime/Driver API、内存/事件/流/错误处理 API、NVCC 编译选项与产物 |
| `source/memory_management.rst` | 内存管理进阶：pinned 内存、统一内存、内存池、VMM、对齐与 OOM |
| `source/memory_model.rst` | 内存层级、一致性模型、`__syncthreads`/fence、warp 原语 |
| `source/async.rst` | 隐式同步点、stream 语义、event、流优先级、多流流水线、CUDA Graph |
| `source/performance.rst` | 性能分析工具、访存优化、bank conflict、指令级优化 |
| `source/libraries.rst` | 常用库实战：cuBLAS、CUB、Thrust、CUTLASS，以及何时自己写 |
| `source/capstone.rst` | 综合实战：softmax 从朴素到接近带宽上限的完整优化链 |
| `source/multi_gpu.rst` | 多卡编程：设备管理、拓扑、P2P、跨卡同步、NCCL |
| `source/advanced.rst` | 贴近硬件：PTX 与内联汇编、Tensor Core |
| `source/appendix.rst` | 常用库速查、环境变量与外部参考资料 |

## 示例

`examples/` 下每个示例都可独立编译运行，`main()` 内含结果校验并打印 `PASS`/`FAIL`：

```bash
make examples          # 编译全部示例，产物在 examples/bin/
make examples-run      # 编译并依次运行（需要 GPU）
make -C examples clean # 清理产物
```

默认架构 `sm_89`，换目标架构用 `make -C examples ARCH=sm_XX`。

## 文档构建

```bash
python3 -m pip install -r requirements.txt
make html          # 构建到 build/html
make serve         # 构建并本地预览（默认 8000 端口）
make format        # 格式化 examples/ 中的 CUDA 代码
make check         # 质量门禁：格式检查 + RST 检查 + 拼写检查 + Sphinx 严格构建
```

工作区的导航页（<http://127.0.0.1:18888/>）使用统一脚本构建到 `_site/`：

```bash
python3 web/build_all.py --only cuda-programming
```

可选安装 pre-commit 钩子：`pre-commit install`。

## 许可

- 文档：CC BY 4.0，见 `LICENSE`
- 示例代码：MIT，见 `LICENSE-code`
