// 多流流水线: 每个 stream 负责一块数据的 H2D -> kernel -> D2H，
// 并与"单流顺序处理"对比耗时
// 编译运行: make -C examples && ./examples/bin/04_streams_pipeline
#include "common.cuh"

constexpr int kStreams = 4;
constexpr int kChunk = 1 << 20; // 每块 1M 个 float = 4 MB
constexpr int kTotal = kStreams * kChunk;
constexpr int kIters = 20;

__global__ void scale_kernel(const float* in, float* out, int n, float k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * k;
    }
}

int main() {
    const size_t total_bytes = static_cast<size_t>(kTotal) * sizeof(float);

    // 异步 memcpy 需要 page-locked 的主机内存才能真正与计算重叠
    float* h_in = nullptr;
    float* h_out = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_in, total_bytes));
    CUDA_CHECK(cudaMallocHost(&h_out, total_bytes));
    for (int i = 0; i < kTotal; ++i) {
        h_in[i] = static_cast<float>(i);
    }

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, total_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, total_bytes));

    cudaStream_t streams[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        CUDA_CHECK(cudaStreamCreate(&streams[s]));
    }

    const float scale = 2.0f;
    // 每个流负责一块数据：H2D -> kernel -> D2H，块内和块间都按流顺序执行
    auto run = [&](int num_streams) {
        const int per = kTotal / num_streams;
        const size_t per_bytes = static_cast<size_t>(per) * sizeof(float);
        const int grid = (per + 255) / 256;
        for (int s = 0; s < num_streams; ++s) {
            const size_t off = static_cast<size_t>(s) * per;
            CUDA_CHECK(cudaMemcpyAsync(d_in + off, h_in + off, per_bytes,
                                       cudaMemcpyHostToDevice, streams[s]));
            scale_kernel<<<grid, 256, 0, streams[s]>>>(d_in + off, d_out + off,
                                                       per, scale);
            CUDA_CHECK_LAST();
            CUDA_CHECK(cudaMemcpyAsync(h_out + off, d_out + off, per_bytes,
                                       cudaMemcpyDeviceToHost, streams[s]));
        }
        for (int s = 0; s < num_streams; ++s) {
            CUDA_CHECK(cudaStreamSynchronize(streams[s]));
        }
    };

    // 计时：单流顺序处理 vs 4 流流水线
    auto time_ms = [&](int num_streams) {
        cudaEvent_t start;
        cudaEvent_t stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        run(num_streams); // 预热
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < kIters; ++i) {
            run(num_streams);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        return ms / kIters;
    };

    run(kStreams);
    const float one_ms = time_ms(1);
    const float many_ms = time_ms(kStreams);

    bool ok = true;
    for (int i = 0; i < kTotal; ++i) {
        if (h_out[i] != h_in[i] * scale) {
            ok = false;
            break;
        }
    }
    std::cout << std::format("Stream pipeline ({} streams, {} elements): {}\n",
                             kStreams, kTotal, ok ? "PASS" : "FAIL");
    std::cout << std::format("single stream  {:7.3f} ms\n", one_ms);
    std::cout << std::format("{} streams      {:7.3f} ms  ({:.2f}x)\n",
                             kStreams, many_ms, one_ms / many_ms);

    for (int s = 0; s < kStreams; ++s) {
        CUDA_CHECK(cudaStreamDestroy(streams[s]));
    }
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFreeHost(h_in));
    CUDA_CHECK(cudaFreeHost(h_out));
    return ok ? 0 : 1;
}
