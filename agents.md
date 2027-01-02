# agents.md — CUDA 编程实战项目

本文件为本项目的 AI 助手与协作者提供上下文与硬性约束。**动手前先读完**，尤其是「文档与示例的唯一来源」和「SEO 单一来源」两节。

## 项目概述

一本面向实战的中文 CUDA 教程，用 reStructuredText 编写、Sphinx 构建，线上托管在 GitHub Pages。

- 目标读者：会 C++、想系统掌握 CUDA 编程与性能优化的开发者
- 内容边界：开发环境、执行模型、Runtime/Driver API、NVCC 编译、内存管理与内存池、内存模型与同步原语、异步执行与多流、性能优化、常用库（cuBLAS/CUB/Thrust/CUTLASS）与多 GPU
- 不深入的内容：编译器与驱动的内部机制（见工作区的 `deep_dive_into_cuda`）、GPU 硬件微架构（见 `gpu_internal`）
- 环境基线：Linux x86-64、CUDA Toolkit 12.x/13.x、`sm_89`（Ada Lovelace，RTX 4060 Laptop）
- 线上地址：<https://noisystreet.github.io/cuda-programming/>

## 目录结构

```
cuda-programming/
├── source/                    # Sphinx 源目录
│   ├── index.rst              # 根文档（toctree 入口，章节顺序即阅读顺序）
│   ├── intro.rst              # 简介与环境配置
│   ├── basics.rst             # 执行模型与基础概念
│   ├── api.rst                # API 与 NVCC 编译选项
│   ├── examples.rst           # 入门示例（向量加法、带宽、launch 开销）
│   ├── patterns.rst           # 并行模式（分块、归约、原子、warp 原语）
│   ├── memory_management.rst  # 内存管理进阶（pinned/UM/池/VMM）
│   ├── memory_model.rst       # 内存模型与同步原语
│   ├── async.rst              # 异步执行与并发（stream/event/graph）
│   ├── performance.rst        # 性能分析与优化
│   ├── libraries.rst          # 常用库实战（cuBLAS/CUB/Thrust/CUTLASS）
│   ├── capstone.rst           # 综合实战：softmax 优化全过程
│   ├── multi_gpu.rst          # 多卡编程（拓扑/P2P/NCCL）
│   ├── advanced.rst           # 贴近硬件：PTX、内联汇编、Tensor Core
│   ├── appendix.rst           # 附录（速查与外部资料）
│   ├── conf.py                # Sphinx 配置
│   └── _static/               # custom.css 与 mermaid 图（*.mmd）
├── examples/                  # 可编译运行的示例，唯一代码来源
│   ├── common.cuh             # CUDA_CHECK / CUDA_CHECK_LAST 等公共宏
│   ├── 01_hello.cu … 28_softmax_vec.cu
│   ├── driver_kernel.cu       # 只编成 cubin，供 12_driver_api 加载
│   └── Makefile               # nvcc 构建规则，产物在 examples/bin/
├── Makefile                   # 文档构建与质量门禁
├── requirements.txt           # 构建依赖（版本精确 pin）
├── .pre-commit-config.yaml    # 本地钩子
├── .github/workflows/ci.yml   # 质量门禁 + 示例编译
└── .github/workflows/docs.yml # 构建并部署 Pages（含 SEO 注入）
```

## 常用命令

```bash
make html            # 构建文档到 build/html
make serve           # 构建后用 HTTP 服务预览（默认 8000 端口）
make format          # 用 clang-format 格式化 examples/*.cu、*.cuh
make check           # 质量门禁：clang-format 检查 + RST 检查 + 拼写检查 + Sphinx -W 构建
make examples        # 编译全部示例（需要 nvcc）
make examples-run    # 编译并依次运行全部示例（需要 GPU）
make clean           # 清理 build/ 与 examples/bin/
```

工作区统一构建（写入 `_site/`，供 <http://127.0.0.1:18888/> 使用）：

```bash
python3 web/build_all.py --only cuda-programming
```

**改过 `source/index.rst` 的 toctree 之后必须清掉项目的 doctree 缓存再构建**，否则未改动内容的页面不会重写，侧栏仍显示旧的章节编号：

```bash
rm -rf "_site/.doctrees/体系结构/cuda-programming"
python3 web/build_all.py --only "CUDA 编程实战"
```

## 硬性约束

1. **`make check` 必须全绿**。`lint` 目标用 `-W --keep-going` 构建，任何 Sphinx 警告都视为失败；不要为了让告警消失而放宽 `-W`。拼写检查的范围与 CI 对齐（扫全部 git 已跟踪的文本文件），`LICENSE`、`Makefile`、CI 配置也在其中。
1.1 **先装 pre-commit hook 再动手**：`pre-commit install`（只需一次）。CI 的 `check` 任务跑的就是 `.pre-commit-config.yaml` 里的 10 个 hook，本地不装就会漏掉 `end-of-file-fixer`、`check-yaml`、`detect-private-key` 这些 `make check` 不覆盖的项——曾经因此让 `LICENSE` 缺末尾换行、`reused` 被写成带连字符的形式，一路合进 PR。
2. **文档与示例的唯一来源是 `examples/`**。正文要展示示例代码时，一律用 `literalinclude` 引用，不得复制粘贴代码块：
   ```rst
   .. literalinclude:: ../examples/09_reduction.cu
      :language: cuda
      :start-at: // 经典写法
      :end-before: // 更快的写法
   ```
   优先用 `:start-at:` / `:end-before:` 这类文本锚点而不是 `:lines:` 行号，改代码时不会悄悄错位；找不到锚点时 Sphinx 会直接报错，这正是我们要的行为。
3. **正文中的教学性伪代码是例外**。仅当片段无法从 `examples/` 中原样取出（省略了无关上下文、或纯示意）时，才用 `.. code-block:: cuda`，并在紧邻正文里注明它不是可运行代码。
4. **新增示例必须可编译运行**。文件名形如 `NN_name.cu`，`main()` 里要有结果校验并打印 `PASS`/`FAIL`，失败返回非 0；同时在 `source/examples.rst` 的示例一览表里登记，并在讲解它的章节（`examples.rst` 或对应专题章节）里用 `literalinclude` 引用。
5. **示例必须通过 clang-format**（`.clang-format` 已固定风格），提交前跑 `make format`。
6. **SEO 单一来源**：线上元数据（description / canonical / OG / Twitter / JSON-LD / sitemap）由 `.github/workflows/docs.yml` 里的共享 action `noisystreet/noisystreet.github.io/.github/actions/seo` 统一注入。**不要**在 `source/_templates/` 里再写 `layout.html`，也不要在 `conf.py` 里挂 sitemap 钩子 —— 两套并存会产生重复 meta 标签。要改文案，改 action 的 `description` 入参。
7. **不改生成产物**：`build/`、`examples/bin/`、`_site/` 都是产物，已在 `.gitignore` 中忽略。
8. **不做破坏性 git 操作**：不 `push --force`、不 `reset --hard`；改动先在分支上完成并自检，默认不主动推送。

## 写作规范

- 中文正文，专有名词（CUDA、NVCC、warp、bank conflict、`fmaf` 等）保留原文；中英文之间加空格。
- 示例按 C++20 编写，输出统一用 `std::cout << std::format(...)`（`examples/Makefile` 已设 `-std=c++20`），不要用 `printf` 家族；唯一例外是 kernel 内的设备侧输出，那里只能用 CUDA 自带的 `printf`。文档里手写的片段与示例保持一致。
- 大量使用 ``双反引号`` 标记 API、类型、编译选项、文件名。
- 性能数字必须标注测量条件（GPU 型号、数据规模、是否含传输），并说明绝对值会随 GPU 状态浮动、比值更稳定。
- 涉及"为什么"的地方给机制解释而非结论堆砌；容易踩坑处用 `.. note::` / `.. tip::`，背景与延伸阅读用 `.. seealso::`。
- 跨章引用用 `:doc:`，示例代码位置用仓库相对路径（如 ``examples/06_matmul_tiled.cu``），不要写字面绝对路径或 `file://` 链接。
- 提到工作区其他项目时写出项目目录名（`deep_dive_into_cuda`、`gpu_internal`），便于读者在导航页找到。

## 已知限制

- `make examples` / `make examples-run` 需要本地有 `nvcc` 与 NVIDIA GPU；纯文档环境下可跳过这两步，但涉及示例改动的提交必须至少保证能编译（CI 的 `examples` 任务会用 CUDA 容器编译，不运行）。
- 本机 `nvcc` 在 `/usr/local/cuda/bin/`，**不在 `PATH` 里**（`which nvcc` 查不到）。`examples/Makefile` 通过 `CUDA_HOME ?= /usr/local/cuda` 已经处理好了，所以 `make -C examples` 可直接用；但要手敲 `nvcc` 命令时需写全路径。
- `make check` 依赖 `clang-format`、`sphinx-lint`、`codespell` 三个外部工具，版本见 `requirements.txt`；缺哪个就装哪个，不要注释掉门禁。
- 示例架构默认 `sm_89`，换架构用 `make -C examples ARCH=sm_XX`；不要为跑通某台机器而改默认值。
