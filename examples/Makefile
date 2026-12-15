CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
ARCH ?= sm_89
NVCCFLAGS ?= -O2 -std=c++17 -arch=$(ARCH)

SRCS := $(wildcard *.cu)
BINS := $(patsubst %.cu,bin/%,$(SRCS))

.PHONY: all run clean

all: $(BINS)

bin/%: %.cu common.cuh
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) -o $@ $<

run: all
	@for b in $(BINS); do \
		echo "=== $$b ==="; \
		./$$b || exit 1; \
	done

clean:
	rm -rf bin
