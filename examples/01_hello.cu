// 查询设备信息并启动第一个 kernel
// 编译运行: make -C examples && ./examples/bin/01_hello
#include "common.cuh"

__global__ void hello_kernel() {
    std::printf("Hello from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::printf("Found %d CUDA device(s)\n", count);
    if (count == 0) {
        return 1;
    }

    int runtime_ver = 0;
    int driver_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    std::printf("CUDA driver/runtime: %d.%d / %d.%d\n", driver_ver / 1000,
                (driver_ver % 1000) / 10, runtime_ver / 1000,
                (runtime_ver % 1000) / 10);

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        std::printf("Device %d: %s\n", i, prop.name);
        std::printf("  Compute capability: %d.%d\n", prop.major, prop.minor);
        std::printf("  SM count: %d\n", prop.multiProcessorCount);
        std::printf("  Global memory: %.1f MiB\n",
                    prop.totalGlobalMem / (1024.0 * 1024.0));
        std::printf("  Shared memory per block: %zu KiB\n",
                    prop.sharedMemPerBlock / 1024);
    }

    CUDA_CHECK(cudaSetDevice(0));
    hello_kernel<<<2, 4>>>();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}
