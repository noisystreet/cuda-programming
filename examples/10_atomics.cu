// 原子操作：全局直方图 vs shared memory 私有直方图
// 编译运行: make -C examples && ./examples/bin/10_atomics
#include "common.cuh"

#include <vector>

constexpr int kBlock = 256;
constexpr int kBins = 256;
constexpr int kIters = 3;

// 每个线程直接把计数加到全局直方图上。
// 热点 bin 的所有更新都串行化在同一个地址上。
__global__ void hist_global(const unsigned int* in, int n, int* hist) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(&hist[in[idx] % kBins], 1);
    }
}

// 先用 shared memory 做每个 block 的私有直方图，冲突被限制在 block 内，
// 最后每个 block 只对全局直方图做 kBins 次原子加。
__global__ void hist_shared(const unsigned int* in, int n, int* hist) {
    __shared__ int local[kBins];
    for (int i = threadIdx.x; i < kBins; i += blockDim.x) {
        local[i] = 0;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(&local[in[idx] % kBins], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < kBins; i += blockDim.x) {
        if (local[i] != 0) {
            atomicAdd(&hist[i], local[i]);
        }
    }
}

template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < kIters; ++i) {
        launch();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / kIters;
}

int main() {
    const int n = 1 << 24;
    const int blocks = (n + kBlock - 1) / kBlock;

    std::vector<unsigned int> h_in(static_cast<size_t>(n));
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = static_cast<unsigned int>(i * 2654435761u);
    }
    std::vector<int> h_ref(kBins, 0);
    for (unsigned int v : h_in) {
        ++h_ref[v % kBins];
    }

    unsigned int* d_in = nullptr;
    int* d_hist = nullptr;
    CUDA_CHECK(
        cudaMalloc(&d_in, static_cast<size_t>(n) * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_hist, kBins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(),
                          static_cast<size_t>(n) * sizeof(unsigned int),
                          cudaMemcpyHostToDevice));

    auto run = [&](const char* name, auto kernel, float ms) {
        std::vector<int> got(kBins, 0);
        CUDA_CHECK(cudaMemset(d_hist, 0, kBins * sizeof(int)));
        kernel<<<blocks, kBlock>>>(d_in, n, d_hist);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaMemcpy(got.data(), d_hist, kBins * sizeof(int),
                              cudaMemcpyDeviceToHost));
        std::cout << std::format("{:<8} {:8.3f} ms  {}\n", name, ms,
                                 got == h_ref ? "PASS" : "FAIL");
    };

    const float global_ms = time_ms([&] {
        CUDA_CHECK(cudaMemset(d_hist, 0, kBins * sizeof(int)));
        hist_global<<<blocks, kBlock>>>(d_in, n, d_hist);
    });
    run("global", hist_global, global_ms);

    const float shared_ms = time_ms([&] {
        CUDA_CHECK(cudaMemset(d_hist, 0, kBins * sizeof(int)));
        hist_shared<<<blocks, kBlock>>>(d_in, n, d_hist);
    });
    run("shared", hist_shared, shared_ms);

    std::cout << std::format("speedup: {:.2f}x\n", global_ms / shared_ms);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_hist));
    return 0;
}
