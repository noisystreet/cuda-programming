// 矩阵转置: 朴素实现 vs shared memory 分块实现
// 编译运行: make -C examples && ./examples/bin/05_transpose
#include "common.cuh"

#include <cmath>
#include <vector>

constexpr int TILE = 32;

__global__ void transpose_naive(const float* in, float* out, int rows,
                                int cols) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < cols && y < rows) {
        out[x * rows + y] = in[y * cols + x];
    }
}

__global__ void transpose_tiled(const float* in, float* out, int rows,
                                int cols) {
    // 行宽 +1 的 padding 可以打散转置写回时的 bank conflict
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
    }
    __syncthreads();

    int out_row = blockIdx.x * TILE + threadIdx.y;
    int out_col = blockIdx.y * TILE + threadIdx.x;
    if (out_row < cols && out_col < rows) {
        out[out_row * rows + out_col] = tile[threadIdx.x][threadIdx.y];
    }
}

int main() {
    const int rows = 4096;
    const int cols = 2048;
    const size_t in_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    const size_t out_bytes = in_bytes;

    std::vector<float> h_in(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = static_cast<float>(i % 1000);
    }

    float* d_in = nullptr;
    float* d_naive = nullptr;
    float* d_tiled = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, in_bytes));
    CUDA_CHECK(cudaMalloc(&d_naive, out_bytes));
    CUDA_CHECK(cudaMalloc(&d_tiled, out_bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 预热
    transpose_tiled<<<grid, block>>>(d_in, d_tiled, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());

    float naive_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    transpose_naive<<<grid, block>>>(d_in, d_naive, rows, cols);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&naive_ms, start, stop));

    float tiled_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    transpose_tiled<<<grid, block>>>(d_in, d_tiled, rows, cols);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&tiled_ms, start, stop));

    const size_t out_count = static_cast<size_t>(cols) * rows;
    std::vector<float> h_naive(out_count);
    std::vector<float> h_tiled(out_count);
    CUDA_CHECK(
        cudaMemcpy(h_naive.data(), d_naive, out_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(h_tiled.data(), d_tiled, out_bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    for (int r = 0; r < rows && ok; ++r) {
        for (int c = 0; c < cols; ++c) {
            float expected = h_in[static_cast<size_t>(r) * cols + c];
            if (h_tiled[static_cast<size_t>(c) * rows + r] != expected ||
                h_naive[static_cast<size_t>(c) * rows + r] != expected) {
                ok = false;
                break;
            }
        }
    }

    std::cout << std::format("Transpose {}x{}: {}\n", rows, cols,
                             ok ? "PASS" : "FAIL");
    std::cout << std::format("  naive: {:.3f} ms\n  tiled: {:.3f} ms\n",
                             naive_ms, tiled_ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_naive));
    CUDA_CHECK(cudaFree(d_tiled));
    return ok ? 0 : 1;
}
