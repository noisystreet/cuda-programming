# CUDA 编程实战

CUDA 开发环境、执行模型、API、NVCC、示例、性能优化、常用库与多 GPU 编程实践。

在线文档：<https://noisystreet.github.io/cuda-programming/>

## 构建与检查

```bash
python3 -m pip install -r requirements.txt
make html          # 构建文档
make format        # 格式化 examples/ 中的 CUDA 代码
make check         # 格式检查 + RST 检查 + 拼写检查 + Sphinx 严格构建
make -C examples   # 编译全部 CUDA 示例（需要 nvcc）
```

可选安装 pre-commit 钩子：`pre-commit install`。
