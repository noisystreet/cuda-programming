// cuBLAS 矩阵乘：默认 FP32 与 TF32 两种 math mode 的耗时和精度对照
// 编译运行: make -C examples && ./examples/bin/22_cublas_gemm
#include "common.cuh"

#include <cmath>
#include <cublas_v2.h>
#include <vector>

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::cerr << std::format("cuBLAS error {} at {}:{}\n", (int)st__,  \
                                     __FILE__, __LINE__);                      \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

constexpr int kM = 512;
constexpr int kN = 512;
constexpr int kK = 512;
constexpr int kIters = 20;

template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 3; ++i) {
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

    std::vector<float> h_a(elems_a);
    std::vector<float> h_b(elems_b);
    for (size_t i = 0; i < elems_a; ++i) {
        h_a[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.1f;
    }
    for (size_t i = 0; i < elems_b; ++i) {
        h_b[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.1f;
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, elems_a * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, elems_b * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, elems_c * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), elems_a * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), elems_b * sizeof(float),
                          cudaMemcpyHostToDevice));

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    // 行主序的 C = A * B 要靠"交换 A、B 并交换 m、n"来调列主序的 cuBLAS
    auto gemm = [&] {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, kN, kM, kK,
                                 &alpha, d_b, kN, d_a, kK, &beta, d_c, kN));
    };

    // 双精度参考结果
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
    const double flops = 2.0 * kM * kN * kK;
    auto run = [&](const char* name) {
        gemm();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, elems_c * sizeof(float),
                              cudaMemcpyDeviceToHost));
        const float ms = time_ms(gemm);
        double max_rel = 0.0;
        for (size_t i = 0; i < elems_c; ++i) {
            const double diff = std::fabs(h_c[i] - h_ref[i]);
            max_rel =
                std::max(max_rel, diff / std::max(1.0, std::fabs(h_ref[i])));
        }
        std::cout << std::format(
            "{:<10} {:8.3f} ms  {:7.2f} TFLOPS  max-rel {:.3e}\n", name, ms,
            flops / (ms * 1e9), max_rel);
        return max_rel;
    };

    std::cout << std::format("cuBLAS SGEMM {}x{}x{}, {} iters\n", kM, kN, kK,
                             kIters);
    const double rel_fp32 = run("fp32");

    // TF32 模式：Tensor Core 直接吃 FP32 数据，尾数截到 10 位
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    const double rel_tf32 = run("tf32");

    const bool ok = rel_fp32 < 1e-5 && rel_tf32 < 5e-3;
    std::cout << std::format("precision sanity: {}\n", ok ? "PASS" : "FAIL");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return ok ? 0 : 1;
}
