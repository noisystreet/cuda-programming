// 演示 warp 分歧：同一 warp 内线程走不同分支时，两条路径被串行执行
// 编译运行: make -C examples && ./examples/bin/08_warp_divergence
#include "common.cuh"

#include <vector>

constexpr int kThreads = 256;
constexpr int kIters = 200000;

// 分歧版本：每个 warp 只有前 16 个 lane 干活，另外 16 个 lane 在分支外等待。
// 一个 warp 的所有 lane 共用同一套指令发射资源，因此这些迭代只能串行占满
// 整个 warp。
__global__ void divergent(const float* in, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    float acc = in[idx];
    if (lane < 16) {
        for (int i = 0; i < 2 * kIters; ++i) {
            acc = acc * 1.0000001f + 1.0f;
        }
    }
    out[idx] = acc;
}

// 无分歧版本：所有 lane 执行相同次数的迭代，指令发射没有浪费。
// 总有效工作量与分歧版本相同（32 x kIters == 16 x 2 x kIters）。
__global__ void uniform(const float* in, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = in[idx];
    for (int i = 0; i < kIters; ++i) {
        acc = acc * 1.0000001f + 1.0f;
    }
    out[idx] = acc;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << std::format("Device: {} (sm_{}{})\n", prop.name, prop.major,
                             prop.minor);
    std::cout << std::format("  warp size: {}\n", prop.warpSize);
    std::cout << std::format("  threads per SM: {}\n",
                             prop.maxThreadsPerMultiProcessor);

    // 每个 SM 起 2 个 block，保证有足够的 warp 可供调度
    const int blocks = prop.multiProcessorCount * 2;
    const int count = blocks * kThreads;
    const size_t bytes = static_cast<size_t>(count) * sizeof(float);

    std::vector<float> h_in(static_cast<size_t>(count), 1.0f);
    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 每个 kernel 先跑一次预热，再计时
    divergent<<<blocks, kThreads>>>(d_in, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    divergent<<<blocks, kThreads>>>(d_in, d_out);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float divergent_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&divergent_ms, start, stop));

    uniform<<<blocks, kThreads>>>(d_in, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    uniform<<<blocks, kThreads>>>(d_in, d_out);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float uniform_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&uniform_ms, start, stop));

    std::cout << std::format("divergent: {:.3f} ms\n", divergent_ms);
    std::cout << std::format("uniform:   {:.3f} ms\n", uniform_ms);
    std::cout << std::format("ratio:     {:.2f}x\n", divergent_ms / uniform_ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
