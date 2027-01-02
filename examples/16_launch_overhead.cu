// kernel launch 开销：主机提交耗时、GPU 侧平均耗时，以及"多次 launch vs 一次
// launch" 编译运行: make -C examples && ./examples/bin/16_launch_overhead
#include "common.cuh"

#include <chrono>

constexpr int kBlock = 256;
constexpr int kHostIters = 20000; // 统计平均值的 launch 次数
constexpr int kBatch = 4096;      // 批量合并时的工作块数

__global__ void empty_kernel() {}

__global__ void tiny_kernel(float* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] += 1.0f;
    }
}

// 主机侧提交耗时：只统计 launch 入队的时间，不同步，因此测的是纯 CPU 开销
template <typename Launch> double host_submit_us(Launch launch, int iters) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        launch();
    }
    const auto t1 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

// GPU 侧平均耗时：用 event 包住整批 launch 再除以次数，测的是"连续 launch
// 的吞吐"
template <typename Launch> double device_avg_us(Launch launch, int iters) {
    launch(); // 预热，避免首次 launch 的模块加载开销
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        launch();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms * 1000.0f / iters;
}

int main() {
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

    const double empty_host =
        host_submit_us([] { empty_kernel<<<1, 1>>>(); }, kHostIters);
    const double empty_dev =
        device_avg_us([] { empty_kernel<<<1, 1>>>(); }, kHostIters);
    const double tiny_host =
        host_submit_us([&] { tiny_kernel<<<1, kBlock>>>(d_out); }, kHostIters);
    const double tiny_dev =
        device_avg_us([&] { tiny_kernel<<<1, kBlock>>>(d_out); }, kHostIters);

    std::cout << std::format(
        "空 kernel   : 主机提交 {:6.2f} us/次，连续 launch {:6.2f} us/次\n",
        empty_host, empty_dev);
    std::cout << std::format(
        "单个 block  : 主机提交 {:6.2f} us/次，连续 launch {:6.2f} us/次\n",
        tiny_host, tiny_dev);

    // 同样的工作量，拆成 kBatch 次 launch 还是合成 1 次 launch
    const double split_us = device_avg_us(
        [&] {
            for (int i = 0; i < kBatch; ++i) {
                tiny_kernel<<<1, kBlock>>>(d_out);
            }
        },
        64);
    const double merged_us =
        device_avg_us([&] { tiny_kernel<<<kBatch, kBlock>>>(d_out); }, 64);

    std::cout << std::format(
        "{} 个 block：拆成 {} 次 launch 共 {:.3f} ms，合并成 1 次 launch 共 "
        "{:.3f} ms，相差 {:.1f}x\n",
        kBatch, kBatch, split_us / 1000.0, merged_us / 1000.0,
        split_us / merged_us);

    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
