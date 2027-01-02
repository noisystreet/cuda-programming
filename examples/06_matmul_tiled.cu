// 矩阵乘法: 朴素实现 vs shared memory 分块实现，并与 CPU 结果对比
// 编译运行: make -C examples && ./examples/bin/06_matmul_tiled
#include "common.cuh"

#include <cmath>
#include <vector>

constexpr int TILE = 16;

__global__ void matmul_naive(const float* a, const float* b, float* c, int m,
                             int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (int t = 0; t < k; ++t) {
            sum += a[row * k + t] * b[t * n + col];
        }
        c[row * n + col] = sum;
    }
}

__global__ void matmul_tiled(const float* a, const float* b, float* c, int m,
                             int n, int k) {
    __shared__ float as[TILE][TILE];
    __shared__ float bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int tile_k = 0; tile_k < k; tile_k += TILE) {
        int a_col = tile_k + threadIdx.x;
        int b_row = tile_k + threadIdx.y;
        as[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        bs[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();

        for (int t = 0; t < TILE; ++t) {
            sum += as[threadIdx.y][t] * bs[t][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

int main() {
    const int m = 512;
    const int n = 512;
    const int k = 512;
    std::vector<float> h_a(static_cast<size_t>(m) * k);
    std::vector<float> h_b(static_cast<size_t>(k) * n);
    std::vector<float> h_c(static_cast<size_t>(m) * n);
    std::vector<float> h_ref(static_cast<size_t>(m) * n);

    for (size_t i = 0; i < h_a.size(); ++i) {
        h_a[i] = static_cast<float>((i % 13) - 6) * 0.1f;
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
        h_b[i] = static_cast<float>((i % 7) - 3) * 0.1f;
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    const size_t a_bytes = h_a.size() * sizeof(float);
    const size_t b_bytes = h_b.size() * sizeof(float);
    const size_t c_bytes = h_c.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_a, a_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
    CUDA_CHECK(cudaMalloc(&d_c, c_bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), a_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 预热
    matmul_tiled<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    CUDA_CHECK(cudaDeviceSynchronize());

    float naive_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    matmul_naive<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&naive_ms, start, stop));

    float tiled_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    matmul_tiled<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&tiled_ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, c_bytes, cudaMemcpyDeviceToHost));

    // CPU 参考结果
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int t = 0; t < k; ++t) {
                sum += h_a[static_cast<size_t>(i) * k + t] *
                       h_b[static_cast<size_t>(t) * n + j];
            }
            h_ref[static_cast<size_t>(i) * n + j] = sum;
        }
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < h_c.size(); ++i) {
        max_diff = std::fmax(max_diff, std::fabs(h_c[i] - h_ref[i]));
    }
    bool ok = max_diff < 1e-3f;

    std::cout << std::format("MatMul {}x{}x{}: {} (max diff {:.6f})\n", m, n, k,
                             ok ? "PASS" : "FAIL", max_diff);
    std::cout << std::format("  naive: {:.3f} ms\n  tiled: {:.3f} ms\n",
                             naive_ms, tiled_ms);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return ok ? 0 : 1;
}
