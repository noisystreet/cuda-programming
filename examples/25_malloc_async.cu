// cudaMallocAsync 内存池：分配/释放的开销与 cudaMalloc 对比，并校验池内数据正确
// 编译运行: make -C examples && ./examples/bin/25_malloc_async
#include "common.cuh"

#include <chrono>
#include <vector>

constexpr int kBlock = 256;
constexpr size_t kAllocBytes = 4ull << 20; // 每次 4 MB
constexpr int kRounds = 2000;

__global__ void fill_kernel(int* a, int n, int value) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = value;
    }
}

int main() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int pool_supported = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&pool_supported,
                                      cudaDevAttrMemoryPoolsSupported, device));
    std::cout << std::format("memory pool supported={}\n", pool_supported);
    if (!pool_supported) {
        std::cout << std::format("memory pool unsupported, skip verify\n");
        return 0;
    }

    // 1. cudaMalloc / cudaFree：每次调用都要和驱动确认，free 还会隐式同步
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, kAllocBytes));
    CUDA_CHECK(cudaFree(p));

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kRounds; ++i) {
        CUDA_CHECK(cudaMalloc(&p, kAllocBytes));
        CUDA_CHECK(cudaFree(p));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double malloc_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kRounds;

    // 2. cudaMallocAsync / cudaFreeAsync：走内存池，按 stream 顺序执行
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaMallocAsync(&p, kAllocBytes, stream));
    CUDA_CHECK(cudaFreeAsync(p, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < kRounds; ++i) {
        CUDA_CHECK(cudaMallocAsync(&p, kAllocBytes, stream));
        CUDA_CHECK(cudaFreeAsync(p, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t3 = std::chrono::steady_clock::now();
    const double pool_us =
        std::chrono::duration<double, std::micro>(t3 - t2).count() / kRounds;

    std::cout << std::format("cudaMalloc+cudaFree       {:8.2f} us/round\n",
                             malloc_us);
    std::cout << std::format("cudaMallocAsync+FreeAsync {:8.2f} us/round\n",
                             pool_us);
    std::cout << std::format("speedup: {:.1f}x\n", malloc_us / pool_us);

    // 3. 池里拿到的内存同样可以直接跑 kernel，校验一遍读写
    int* d_buf = nullptr;
    const int n = static_cast<int>(kAllocBytes / sizeof(int));
    CUDA_CHECK(cudaMallocAsync(&d_buf, kAllocBytes, stream));
    fill_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(d_buf, n, 7);
    CUDA_CHECK_LAST();
    std::vector<int> h_buf(n, 0);
    CUDA_CHECK(cudaMemcpyAsync(h_buf.data(), d_buf, kAllocBytes,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        if (h_buf[i] != 7) {
            ok = false;
            break;
        }
    }
    std::cout << std::format("pool memory verify={}\n", ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFreeAsync(d_buf, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << std::format("overall: {}\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
