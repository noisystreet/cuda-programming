// 多流流水线: 每个 stream 负责一块数据的 H2D -> kernel -> D2H
// 编译运行: make -C examples && ./examples/bin/04_streams_pipeline
#include "common.cuh"

__global__ void scale_kernel(const float* in, float* out, int n, float k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * k;
    }
}

int main() {
    const int num_streams = 4;
    const int chunk = 1 << 20;
    const int total = num_streams * chunk;
    const size_t total_bytes = static_cast<size_t>(total) * sizeof(float);
    const size_t chunk_bytes = static_cast<size_t>(chunk) * sizeof(float);

    // 异步 memcpy 需要 page-locked 的主机内存才能真正与计算重叠
    float* h_in = nullptr;
    float* h_out = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_in, total_bytes));
    CUDA_CHECK(cudaMallocHost(&h_out, total_bytes));
    for (int i = 0; i < total; ++i) {
        h_in[i] = static_cast<float>(i);
    }

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, total_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, total_bytes));

    cudaStream_t streams[num_streams];
    for (int s = 0; s < num_streams; ++s) {
        CUDA_CHECK(cudaStreamCreate(&streams[s]));
    }

    const float scale = 2.0f;
    const int block = 256;
    const int grid = (chunk + block - 1) / block;
    for (int s = 0; s < num_streams; ++s) {
        size_t offset = static_cast<size_t>(s) * chunk;
        CUDA_CHECK(cudaMemcpyAsync(d_in + offset, h_in + offset, chunk_bytes,
                                   cudaMemcpyHostToDevice, streams[s]));
        scale_kernel<<<grid, block, 0, streams[s]>>>(d_in + offset,
                                                     d_out + offset, chunk,
                                                     scale);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaMemcpyAsync(h_out + offset, d_out + offset, chunk_bytes,
                                   cudaMemcpyDeviceToHost, streams[s]));
    }

    for (int s = 0; s < num_streams; ++s) {
        CUDA_CHECK(cudaStreamSynchronize(streams[s]));
    }

    bool ok = true;
    for (int i = 0; i < total; ++i) {
        if (h_out[i] != h_in[i] * scale) {
            ok = false;
            break;
        }
    }
    std::printf("Stream pipeline (%d streams, %d elements): %s\n", num_streams,
                total, ok ? "PASS" : "FAIL");

    for (int s = 0; s < num_streams; ++s) {
        CUDA_CHECK(cudaStreamDestroy(streams[s]));
    }
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFreeHost(h_in));
    CUDA_CHECK(cudaFreeHost(h_out));
    return ok ? 0 : 1;
}
