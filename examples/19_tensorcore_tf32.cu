// Tensor Core 精度谱系：FP32（CUDA core）、TF32、FP16 三种路径的误差与吞吐对照
// 编译运行: make -C examples && ./examples/bin/19_tensorcore_tf32
#include "common.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>

namespace wmma = nvcuda::wmma;

constexpr int kM = 512;
constexpr int kN = 512;
constexpr int kK = 512;
constexpr int kIters = 20;
constexpr int kTile = 16;

// 基线：CUDA core 上的 FP32 分块矩阵乘（与 06_matmul_tiled 同构）
__global__ void matmul_fp32(const float* __restrict__ a,
                            const float* __restrict__ b, float* __restrict__ c,
                            int m, int n, int k) {
    __shared__ float as[kTile][kTile];
    __shared__ float bs[kTile][kTile];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < k; t += kTile) {
        as[threadIdx.y][threadIdx.x] = a[row * k + t + threadIdx.x];
        bs[threadIdx.y][threadIdx.x] = b[(t + threadIdx.y) * n + col];
        __syncthreads();
        for (int i = 0; i < kTile; ++i) {
            acc += as[threadIdx.y][i] * bs[i][threadIdx.x];
        }
        __syncthreads();
    }
    c[row * n + col] = acc;
}

// FP16 输入、FP32 累加：WMMA 分片 16x16x16
__global__ void matmul_wmma_fp16(const half* __restrict__ a,
                                 const half* __restrict__ b,
                                 float* __restrict__ c, int m, int n, int k) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const int tile_row = blockIdx.y * 16;
    const int tile_col = blockIdx.x * 16;
    for (int t = 0; t < k; t += 16) {
        wmma::load_matrix_sync(a_frag, a + tile_row * k + t, k);
        wmma::load_matrix_sync(b_frag, b + t * n + tile_col, n);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(c + tile_row * n + tile_col, c_frag, n,
                            wmma::mem_row_major);
}

// FP32 输入、TF32 运算：分片退化为 16x16x8，载入后要手动舍入到 10 位尾数
__global__ void matmul_wmma_tf32(const float* __restrict__ a,
                                 const float* __restrict__ b,
                                 float* __restrict__ c, int m, int n, int k) {
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major>
        a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                   wmma::row_major>
        b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const int tile_row = blockIdx.y * 16;
    const int tile_col = blockIdx.x * 16;
    for (int t = 0; t < k; t += 8) {
        wmma::load_matrix_sync(a_frag, a + tile_row * k + t, k);
        wmma::load_matrix_sync(b_frag, b + t * n + tile_col, n);
        // 不调用这一步，进的仍是 FP32 尾数，只是用 Tensor Core
        // 做了一次无意义的搬运
        for (unsigned i = 0; i < a_frag.num_elements; ++i) {
            a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
        }
        for (unsigned i = 0; i < b_frag.num_elements; ++i) {
            b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
        }
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(c + tile_row * n + tile_col, c_frag, n,
                            wmma::mem_row_major);
}

template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < kIters; ++i) {
        launch();
    }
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
    const size_t elems_a = static_cast<size_t>(kM) * kK;
    const size_t elems_b = static_cast<size_t>(kK) * kN;
    const size_t elems_c = static_cast<size_t>(kM) * kN;

    // 三条路径共用同一份 FP32 输入；FP16 路径额外把输入量化成 half，
    // 这样误差差异只来自"输入被舍入到多少位"和"累加精度"，而不是数据本身不同
    std::vector<float> h_a(elems_a);
    std::vector<float> h_b(elems_b);
    std::vector<half> h_a16(elems_a);
    std::vector<half> h_b16(elems_b);
    for (size_t i = 0; i < elems_a; ++i) {
        h_a[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.1f;
        h_a16[i] = __float2half(h_a[i]);
    }
    for (size_t i = 0; i < elems_b; ++i) {
        h_b[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.1f;
        h_b16[i] = __float2half(h_b[i]);
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    half* d_a16 = nullptr;
    half* d_b16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, elems_a * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, elems_b * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, elems_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a16, elems_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b16, elems_b * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), elems_a * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), elems_b * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a16, h_a16.data(), elems_a * sizeof(half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b16, h_b16.data(), elems_b * sizeof(half),
                          cudaMemcpyHostToDevice));

    // 双精度参考结果（CPU 侧算一次）
    std::vector<double> h_ref(elems_c);
    for (int i = 0; i < kM; ++i) {
        for (int j = 0; j < kN; ++j) {
            double sum = 0.0;
            for (int t = 0; t < kK; ++t) {
                sum +=
                    static_cast<double>(h_a[static_cast<size_t>(i) * kK + t]) *
                    static_cast<double>(h_b[static_cast<size_t>(t) * kN + j]);
            }
            h_ref[static_cast<size_t>(i) * kN + j] = sum;
        }
    }

    std::vector<float> h_c(elems_c);
    const dim3 block(kTile, kTile);
    const dim3 grid(kN / kTile, kM / kTile);
    const dim3 warp_grid(kN / 16, kM / 16);
    const double flops = 2.0 * kM * kN * kK;

    auto run = [&](auto launch, const char* name) {
        launch();
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, elems_c * sizeof(float),
                              cudaMemcpyDeviceToHost));
        const float ms = time_ms(launch);
        double max_abs = 0.0;
        double max_rel = 0.0;
        for (size_t i = 0; i < elems_c; ++i) {
            const double diff = std::fabs(h_c[i] - h_ref[i]);
            max_abs = std::max(max_abs, diff);
            max_rel =
                std::max(max_rel, diff / std::max(1.0, std::fabs(h_ref[i])));
        }
        std::cout << std::format("{:<12} {:8.3f} ms  {:7.2f} TFLOPS  max-abs "
                                 "{:.3e}  max-rel {:.3e}\n",
                                 name, ms, flops / (ms * 1e9), max_abs,
                                 max_rel);
        return max_rel;
    };

    std::cout << std::format("M=N=K={}, {} iters\n", kM, kIters);
    const double rel_fp32 =
        run([&] { matmul_fp32<<<grid, block>>>(d_a, d_b, d_c, kM, kN, kK); },
            "fp32");
    const double rel_tf32 = run(
        [&] { matmul_wmma_tf32<<<warp_grid, 32>>>(d_a, d_b, d_c, kM, kN, kK); },
        "tf32-wmma");
    const double rel_fp16 = run(
        [&] {
            matmul_wmma_fp16<<<warp_grid, 32>>>(d_a16, d_b16, d_c, kM, kN, kK);
        },
        "fp16-wmma");

    // 门槛只用来确认"误差在各自格式的预期量级内"，不是精度标准：
    // fp32 应在 1e-6 以下，tf32/fp16 的 10 位尾数对应 1e-3 量级
    const bool ok = rel_fp32 < 1e-5 && rel_tf32 < 5e-3 && rel_fp16 < 5e-3;
    std::cout << std::format("precision sanity: {}\n", ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_a16));
    CUDA_CHECK(cudaFree(d_b16));
    return ok ? 0 : 1;
}
