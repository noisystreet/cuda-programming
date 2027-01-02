// Unified Memory：页错误迁移、cudaMemPrefetchAsync 与 cudaMemAdvise 的效果
// 编译运行: make -C examples && ./examples/bin/24_unified_memory
#include "common.cuh"

#include <vector>

constexpr size_t kFloats = 64ull << 20; // 64M 个 float = 256 MB
constexpr size_t kBytes = kFloats * sizeof(float);
constexpr int kBlock = 256;

// CUDA 13 起 prefetch/advise 用 cudaMemLocation 描述目标位置，不再是裸设备号
cudaMemLocation device_location(int dev) {
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice;
    loc.id = dev;
    return loc;
}

cudaMemLocation host_location() {
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeHost;
    loc.id = 0;
    return loc;
}

__global__ void scale_kernel(float* a, size_t n) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        a[i] = a[i] * 2.0f;
    }
}

// 只读扫描，用来把数据"焐热"到某一侧
__global__ void sum_kernel(const float* a, size_t n, float* out) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    float acc = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        acc += a[i];
    }
    if (acc == -1.0f) { // 防止被优化掉，正常数据不会命中
        atomicAdd(out, acc);
    }
}

template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

int main() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::cout << std::format(
        "managedMemory={} concurrentManagedAccess={} pageableMemoryAccess={}\n",
        prop.managedMemory, prop.concurrentManagedAccess,
        prop.pageableMemoryAccess);

    int sm_count = prop.multiProcessorCount;
    const int grid = sm_count * 16;

    float* a = nullptr;
    CUDA_CHECK(cudaMallocManaged(&a, kBytes));
    // 主机侧写入 = 首次触碰，此时页驻留在主机内存
    for (size_t i = 0; i < kFloats; ++i) {
        a[i] = 1.0f;
    }

    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));

    // 1. 首次让 GPU 读：数据还在主机内存，靠页错误逐页迁移
    const float fault_ms =
        time_ms([&] { sum_kernel<<<grid, kBlock>>>(a, kFloats, d_out); });
    // 2. 再跑一次：数据已经在显存里，没有页错误
    const float warm_ms =
        time_ms([&] { sum_kernel<<<grid, kBlock>>>(a, kFloats, d_out); });

    // 3. 主动预取回主机，再让 GPU 访问，等价于把迁移成本显式化
    CUDA_CHECK(cudaMemPrefetchAsync(a, kBytes, host_location(), 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const float after_prefetch_host_ms =
        time_ms([&] { sum_kernel<<<grid, kBlock>>>(a, kFloats, d_out); });

    // 4. 声明"以只读为主"，让驱动可以在显存里保留一份副本
    CUDA_CHECK(cudaMemAdvise(a, kBytes, cudaMemAdviseSetReadMostly,
                             device_location(device)));
    CUDA_CHECK(
        cudaMemPrefetchAsync(a, kBytes, device_location(device), 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const float advise_ms =
        time_ms([&] { sum_kernel<<<grid, kBlock>>>(a, kFloats, d_out); });

    std::cout << std::format("gpu read, 含页错误迁移       {:8.3f} ms\n",
                             fault_ms);
    std::cout << std::format("gpu read, 数据已在显存       {:8.3f} ms\n",
                             warm_ms);
    std::cout << std::format("prefetch 回主机后再读        {:8.3f} ms\n",
                             after_prefetch_host_ms);
    std::cout << std::format("advise(read-mostly)+prefetch {:8.3f} ms\n",
                             advise_ms);

    // 校验：把数据乘 2 后再求和，结果应为 2 * n（全程走 managed 指针）
    // 写之前先撤销 read-mostly 建议，否则驱动要额外处理副本失效
    CUDA_CHECK(cudaMemAdvise(a, kBytes, cudaMemAdviseUnsetReadMostly,
                             device_location(device)));
    CUDA_CHECK(
        cudaMemPrefetchAsync(a, kBytes, device_location(device), 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    scale_kernel<<<grid, kBlock>>>(a, kFloats);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemPrefetchAsync(a, kBytes, host_location(), 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    bool ok = true;
    for (size_t i = 0; i < kFloats; i += 1u << 20) {
        if (a[i] != 2.0f) {
            ok = false;
            break;
        }
    }
    std::cout << std::format("managed scale verify={}\n", ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(d_out));
    return ok ? 0 : 1;
}
