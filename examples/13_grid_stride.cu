// 访存带宽型 kernel 的三种写法：一次性覆盖、grid-stride loop、向量化访存
// 编译运行: make -C examples && ./examples/bin/13_grid_stride
#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

constexpr int kBlock = 256;
constexpr int kIters = 20;
constexpr float kAlpha = 2.0f;

// 每处理一个元素需要读 x、读 y、写 y，共 12 字节访存
constexpr double kBytesPerElement = 3.0 * sizeof(float);

// 1. 一次性覆盖：线程数等于元素数，grid 随数据规模线性增长
__global__ void saxpy_once(const float* __restrict__ x, float* __restrict__ y,
                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = fmaf(kAlpha, x[i], y[i]);
    }
}

// 2. grid-stride loop：grid 尺寸由硬件并行度决定，每个线程循环处理多个元素
__global__ void saxpy_stride(const float* __restrict__ x, float* __restrict__ y,
                             int n) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = fmaf(kAlpha, x[i], y[i]);
    }
}

// 3. 在 grid-stride 基础上做 128-bit 向量化：一次搬运 4 个 float
__global__ void saxpy_vec4(const float4* __restrict__ x, float4* __restrict__ y,
                           int n4) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 xv = x[i];
        float4 yv = y[i];
        yv.x = fmaf(kAlpha, xv.x, yv.x);
        yv.y = fmaf(kAlpha, xv.y, yv.y);
        yv.z = fmaf(kAlpha, xv.z, yv.z);
        yv.w = fmaf(kAlpha, xv.w, yv.w);
        y[i] = yv;
    }
}

// 对同一份输入依次跑多次，取平均耗时
template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < kIters; ++i) {
        launch(); // 预热并摊薄单次测量误差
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
    const int n = 1 << 24; // 16M 个元素，约 64 MiB
    const int n4 = n / 4;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, saxpy_stride, kBlock, 0));

    const int blocks_once = (n + kBlock - 1) / kBlock;
    // 同时驻留的上限：SM 数 × 每个 SM 能驻留的 block 数
    const int blocks_max = prop.multiProcessorCount * blocks_per_sm;
    const int blocks = std::min(blocks_once, blocks_max);

    std::cout << std::format("device: {}, {} SMs, resident blocks: {}\n",
                             prop.name, prop.multiProcessorCount, blocks_max);

    std::vector<float> h_x(n, 1.0f);
    std::vector<float> h_y(n, 2.0f);

    float* d_x = nullptr;
    float* d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), bytes, cudaMemcpyHostToDevice));
    // cudaMalloc 的返回值至少 256 字节对齐，可以直接按 float4 解释
    const float4* d_x4 = reinterpret_cast<const float4*>(d_x);
    float4* d_y4 = reinterpret_cast<float4*>(d_y);

    auto report = [&](const char* name, float ms, int grid) {
        const double gbs = kBytesPerElement * n / (ms * 1e-3) / 1e9;
        std::cout << std::format("{:<12} grid={:<6} {:8.3f} ms  {:7.2f} GB/s\n",
                                 name, grid, ms, gbs);
    };

    const float ms_once =
        time_ms([&] { saxpy_once<<<blocks_once, kBlock>>>(d_x, d_y, n); });
    report("once", ms_once, blocks_once);

    const float ms_stride =
        time_ms([&] { saxpy_stride<<<blocks, kBlock>>>(d_x, d_y, n); });
    report("grid-stride", ms_stride, blocks);

    const float ms_vec =
        time_ms([&] { saxpy_vec4<<<blocks, kBlock>>>(d_x4, d_y4, n4); });
    report("float4", ms_vec, blocks);

    std::cout << std::format(
        "speedup stride/once: {:.2f}x, vec4/stride: {:.2f}x\n",
        ms_once / ms_stride, ms_stride / ms_vec);

    // 复位 y 后单独跑一次向量化版本，校验结果正确性
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), bytes, cudaMemcpyHostToDevice));
    saxpy_vec4<<<blocks, kBlock>>>(d_x4, d_y4, n4);
    CUDA_CHECK_LAST();

    std::vector<float> h_out(n);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        if (std::fabs(h_out[i] - (kAlpha * h_x[i] + h_y[i])) > 1e-4f) {
            ok = false;
            break;
        }
    }
    std::cout << std::format("verify float4: {}\n", ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    return ok ? 0 : 1;
}
