// 查询设备信息并启动第一个 kernel
// 编译运行: make -C examples && ./examples/bin/01_hello
#include "common.cuh"

__global__ void hello_kernel() {
    // 设备侧没有 std::format 与 std::cout，这里用 CUDA 自带的 printf
    printf("Hello from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::cout << std::format("Found {} CUDA device(s)\n", count);
    if (count == 0) {
        return 1;
    }

    int runtime_ver = 0;
    int driver_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    std::cout << std::format("CUDA driver/runtime: {}.{} / {}.{}\n",
                             driver_ver / 1000, (driver_ver % 1000) / 10,
                             runtime_ver / 1000, (runtime_ver % 1000) / 10);

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        std::cout << std::format("Device {}: {}\n", i, prop.name);
        std::cout << std::format("  Compute capability: {}.{}\n", prop.major,
                                 prop.minor);
        std::cout << std::format("  SM count: {}\n", prop.multiProcessorCount);
        std::cout << std::format("  Global memory: {:.1f} MiB\n",
                                 prop.totalGlobalMem / (1024.0 * 1024.0));
        std::cout << std::format("  Shared memory per block: {} KiB\n",
                                 prop.sharedMemPerBlock / 1024);
    }

    CUDA_CHECK(cudaSetDevice(0));
    hello_kernel<<<2, 4>>>();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}
