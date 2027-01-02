CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
ARCH ?= sm_89
NVCCFLAGS ?= -O2 -std=c++20 -arch=$(ARCH)

# driver_kernel.cu 只用来生成 kernel 模块，供 12_driver_api 加载，
# 不单独链接成可执行文件
SRCS := $(filter-out driver_kernel.cu,$(wildcard *.cu))
BINS := $(patsubst %.cu,bin/%,$(SRCS))
MODULE := bin/driver_kernel.cubin

# 只有 driver API 示例需要显式链接 libcuda
bin/12_driver_api: LDLIBS += -lcuda

# cuBLAS 示例需要链接 libcublas
bin/22_cublas_gemm: LDLIBS += -lcublas

.PHONY: all run clean

all: $(BINS) $(MODULE)

bin/%: %.cu common.cuh
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) -o $@ $< $(LDLIBS)

$(MODULE): driver_kernel.cu
	@mkdir -p bin
	$(NVCC) -cubin $(NVCCFLAGS) -o $@ $<

run: all
	@for b in $(BINS); do \
		echo "=== $$b ==="; \
		./$$b || exit 1; \
	done

clean:
	rm -rf bin
