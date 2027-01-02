// Tensor Core 矩阵乘法: 使用 WMMA API（M、N、K 均为 16 的倍数）
// 编译运行: make -C examples && ./examples/bin/07_matmul_wmma
#include "common.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>

namespace wmma = nvcuda::wmma;

constexpr int WM = 16;
constexpr int WN = 16;
constexpr int WK = 16;

__global__ void wmma_matmul(const half* a, const half* b, float* c, int m,
                            int n, int k) {
    wmma::fragment<wmma::matrix_a, WM, WN, WK, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WM, WN, WK, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WM, WN, WK, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int tile_row = blockIdx.y * WM;
    int tile_col = blockIdx.x * WN;
    for (int t = 0; t < k; t += WK) {
        // ldm 为行主序矩阵的 leading dimension：A 是 K，B 是 N
        wmma::load_matrix_sync(a_frag, a + tile_row * k + t, k);
        wmma::load_matrix_sync(b_frag, b + t * n + tile_col, n);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(c + tile_row * n + tile_col, c_frag, n,
                            wmma::mem_row_major);
}

int main() {
    const int m = 256;
    const int n = 256;
    const int k = 256;

    std::vector<half> h_a(static_cast<size_t>(m) * k);
    std::vector<half> h_b(static_cast<size_t>(k) * n);
    std::vector<float> h_c(static_cast<size_t>(m) * n);

    for (size_t i = 0; i < h_a.size(); ++i) {
        h_a[i] = __float2half(static_cast<float>(static_cast<int>(i % 5) - 2));
    }
    for (size_t i = 0; i < h_b.size(); ++i) {
        h_b[i] = __float2half(static_cast<float>(static_cast<int>(i % 3) - 1));
    }

    half* d_a = nullptr;
    half* d_b = nullptr;
    float* d_c = nullptr;
    const size_t a_bytes = h_a.size() * sizeof(half);
    const size_t b_bytes = h_b.size() * sizeof(half);
    const size_t c_bytes = h_c.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_a, a_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, b_bytes));
    CUDA_CHECK(cudaMalloc(&d_c, c_bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), a_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_bytes, cudaMemcpyHostToDevice));

    dim3 grid(n / WN, m / WM);
    wmma_matmul<<<grid, 32>>>(d_a, d_b, d_c, m, n, k);
    CUDA_CHECK_LAST();
    // 结果要在同步完成后再拷贝回主机
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, c_bytes, cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float ref = 0.0f;
            for (int t = 0; t < k; ++t) {
                ref += __half2float(h_a[static_cast<size_t>(i) * k + t]) *
                       __half2float(h_b[static_cast<size_t>(t) * n + j]);
            }
            max_diff = std::fmax(
                max_diff, std::fabs(h_c[static_cast<size_t>(i) * n + j] - ref));
        }
    }
    bool ok = max_diff < 1e-2f;
    std::cout << std::format("WMMA MatMul {}x{}x{}: {} (max diff {:.4f})\n", m,
                             n, k, ok ? "PASS" : "FAIL", max_diff);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return ok ? 0 : 1;
}
