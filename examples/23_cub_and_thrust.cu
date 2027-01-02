// CUB 与 Thrust：库提供的归约、前缀和、排序原语，与本项目手写实现的结果对照
// 编译运行: make -C examples && ./examples/bin/23_cub_and_thrust
#include "common.cuh"

#include <cub/cub.cuh>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

#include <algorithm>
#include <vector>

constexpr int kIters = 20;
// 取值压到 0~63，保证 16M 个数的前缀和不会超过 int 上限
constexpr int kBitmask = 0x3f;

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
    bool ok = true;
    const int n = 1 << 24; // 16M 个 int，与 09_reduction 的规模一致
    const size_t bytes = static_cast<size_t>(n) * sizeof(int);

    std::vector<int> h_in(n);
    for (int i = 0; i < n; ++i) {
        h_in[i] = (i * 2654435761u) & kBitmask;
    }
    // 16M 个 0~65535 的和已经超过 int 上限，累加类型必须是 64 位
    long long ref_sum = 0;
    for (int v : h_in) {
        ref_sum += v;
    }

    int* d_in = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    // 1. CUB DeviceReduce::Sum：输入是 int，累加类型用 long long
    {
        long long* d_sum = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sum, sizeof(long long)));
        void* temp = nullptr;
        size_t temp_bytes = 0;
        cub::DeviceReduce::Sum(nullptr, temp_bytes, d_in, d_sum, n);
        CUDA_CHECK(cudaMalloc(&temp, temp_bytes));

        auto run = [&] {
            cub::DeviceReduce::Sum(temp, temp_bytes, d_in, d_sum, n);
        };
        run();
        long long sum = 0;
        CUDA_CHECK(
            cudaMemcpy(&sum, d_sum, sizeof(long long), cudaMemcpyDeviceToHost));
        const float ms = time_ms(run);
        const bool sum_ok = (sum == ref_sum);
        std::cout << std::format(
            "cub device-reduce       {:8.3f} ms  verify={}\n", ms,
            sum_ok ? "PASS" : "FAIL");
        ok &= sum_ok;

        CUDA_CHECK(cudaFree(temp));
        CUDA_CHECK(cudaFree(d_sum));
    }

    // 2. CUB DeviceScan::InclusiveSum：同样用 long long 输出避免溢出
    {
        const size_t out_bytes = static_cast<size_t>(n) * sizeof(long long);
        long long* d_scan = nullptr;
        CUDA_CHECK(cudaMalloc(&d_scan, out_bytes));
        void* temp = nullptr;
        size_t temp_bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, d_in, d_scan, n);
        CUDA_CHECK(cudaMalloc(&temp, temp_bytes));

        auto run = [&] {
            cub::DeviceScan::InclusiveSum(temp, temp_bytes, d_in, d_scan, n);
        };
        run();
        CUDA_CHECK(cudaDeviceSynchronize());
        const float ms = time_ms(run);

        std::vector<long long> h_scan(n);
        CUDA_CHECK(cudaMemcpy(h_scan.data(), d_scan, out_bytes,
                              cudaMemcpyDeviceToHost));
        bool scan_ok = true;
        long long running = 0;
        for (int i = 0; i < n; ++i) {
            running += h_in[i];
            if (h_scan[i] != running) {
                scan_ok = false;
                break;
            }
        }
        std::cout << std::format(
            "cub inclusive-scan      {:8.3f} ms  verify={}\n", ms,
            scan_ok ? "PASS" : "FAIL");
        ok &= scan_ok;

        CUDA_CHECK(cudaFree(temp));
        CUDA_CHECK(cudaFree(d_scan));
    }

    // 3. CUB DeviceRadixSort::SortPairs：输入缓冲不会被改写，可以反复排序
    {
        int* d_keys_out = nullptr;
        int* d_values = nullptr;
        int* d_values_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_keys_out, bytes));
        CUDA_CHECK(cudaMalloc(&d_values, bytes));
        CUDA_CHECK(cudaMalloc(&d_values_out, bytes));
        CUDA_CHECK(cudaMemcpy(d_values, d_in, bytes, cudaMemcpyHostToDevice));

        void* temp = nullptr;
        size_t temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, d_in, d_keys_out,
                                        d_values, d_values_out, n);
        CUDA_CHECK(cudaMalloc(&temp, temp_bytes));

        auto run = [&] {
            cub::DeviceRadixSort::SortPairs(temp, temp_bytes, d_in, d_keys_out,
                                            d_values, d_values_out, n);
        };
        run();
        CUDA_CHECK(cudaDeviceSynchronize());
        const float ms = time_ms(run);

        std::vector<int> h_sorted(n);
        CUDA_CHECK(cudaMemcpy(h_sorted.data(), d_keys_out, bytes,
                              cudaMemcpyDeviceToHost));
        // 排序前后元素总和不变，再要求非递减，足以确认结果不是乱的
        long long sorted_sum = 0;
        for (int v : h_sorted) {
            sorted_sum += v;
        }
        const bool sort_ok = std::is_sorted(h_sorted.begin(), h_sorted.end()) &&
                             sorted_sum == ref_sum;
        std::cout << std::format(
            "cub radix-sort          {:8.3f} ms  verify={}\n", ms,
            sort_ok ? "PASS" : "FAIL");
        ok &= sort_ok;

        CUDA_CHECK(cudaFree(temp));
        CUDA_CHECK(cudaFree(d_keys_out));
        CUDA_CHECK(cudaFree(d_values));
        CUDA_CHECK(cudaFree(d_values_out));
    }

    // 4. Thrust：同样的事用 STL 风格写一遍
    {
        thrust::device_vector<int> d_vec(h_in.begin(), h_in.end());
        const long long sum = thrust::reduce(d_vec.begin(), d_vec.end(), 0LL);
        const bool reduce_ok = (sum == ref_sum);

        auto run = [&] { thrust::sort(d_vec.begin(), d_vec.end()); };
        run();
        const float ms = time_ms(run);
        const bool sort_ok = thrust::is_sorted(d_vec.begin(), d_vec.end());

        std::cout << std::format(
            "thrust sort             {:8.3f} ms  verify={}\n", ms,
            sort_ok ? "PASS" : "FAIL");
        std::cout << std::format("thrust reduce           verify={}\n",
                                 reduce_ok ? "PASS" : "FAIL");
        ok &= reduce_ok && sort_ok;
    }

    CUDA_CHECK(cudaFree(d_in));
    std::cout << std::format("overall: {}\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
