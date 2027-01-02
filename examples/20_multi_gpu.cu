// 多 GPU：设备枚举、P2P
// 能力矩阵、跨卡拷贝校验与带宽（单卡机器自动跳过跨卡部分） 编译运行: make -C
// examples && ./examples/bin/20_multi_gpu
#include "common.cuh"

#include <cstring>
#include <vector>

constexpr size_t kBytes = 64ull << 20; // 每块 64 MB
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
    // 1. 枚举设备，并检查任意两块卡之间能否直接用对方的显存地址
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::cout << std::format("visible devices: {}\n", count);
    bool ok = (count > 0);

    for (int d = 0; d < count; ++d) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
        std::cout << std::format(
            "[{}] {:<28} SMs={:2} mem={:5.1f} GB cc={}.{} pci={:04}:{:02}.0\n",
            d, prop.name, prop.multiProcessorCount,
            static_cast<double>(prop.totalGlobalMem) / (1ull << 30), prop.major,
            prop.minor, prop.pciDomainID, prop.pciBusID);
    }

    // P2P 能力矩阵：i -> j 能否直接用对方的显存地址做拷贝
    std::vector<std::vector<int>> peer(count, std::vector<int>(count, 0));
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            if (i == j) {
                continue;
            }
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, i, j));
            peer[i][j] = can;
        }
    }
    for (int i = 0; i < count; ++i) {
        std::cout << std::format("peer from {}:", i);
        for (int j = 0; j < count; ++j) {
            std::cout << std::format(" {}", peer[i][j]);
        }
        std::cout << std::format("\n");
    }

    if (count < 2) {
        std::cout << std::format("single GPU: peer-copy path skipped\n");
        std::cout << std::format("overall: {}\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    // 2. 双向开启 peer access，并准备数据：src 在 0 号卡，dst 在 1 号卡
    for (int i = 0; i < count && i < 2; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        for (int j = 0; j < count && j < 2; ++j) {
            if (i == j || !peer[i][j]) {
                continue;
            }
            cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
            if (err != cudaSuccess &&
                err != cudaErrorPeerAccessAlreadyEnabled) {
                CUDA_CHECK(err);
            }
        }
    }

    void* d_src = nullptr;
    void* d_dst = nullptr;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_src, kBytes));
    CUDA_CHECK(cudaSetDevice(1));
    CUDA_CHECK(cudaMalloc(&d_dst, kBytes));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::vector<unsigned char> h_src(kBytes);
    std::vector<unsigned char> h_dst(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) {
        h_src[i] = static_cast<unsigned char>(i * 31 + 7);
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), kBytes, cudaMemcpyHostToDevice));

    // 3. 跨卡拷贝要在目标设备的上下文里发起，流也必须是该设备上的流
    CUDA_CHECK(cudaSetDevice(1));
    auto copy = [&] {
        CUDA_CHECK(cudaMemcpyPeerAsync(d_dst, 1, d_src, 0, kBytes, stream));
    };
    copy();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, kBytes, cudaMemcpyDeviceToHost));
    const bool same = (std::memcmp(h_src.data(), h_dst.data(), kBytes) == 0);

    const float ms = time_ms(copy);
    const double gbps = static_cast<double>(kBytes) / (ms * 1e6);
    std::cout << std::format(
        "peer-copy 0->1 {:7.3f} ms {:7.1f} GB/s verify={}\n", ms, gbps,
        same ? "PASS" : "FAIL");
    ok &= same;

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaStreamDestroy(stream));

    std::cout << std::format("overall: {}\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
