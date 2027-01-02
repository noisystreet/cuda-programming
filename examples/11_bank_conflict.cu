// shared memory bank conflict：同一列访问在有无 padding 时的耗时差异
// 编译运行: make -C examples && ./examples/bin/11_bank_conflict
#include "common.cuh"

constexpr int kLanes = 32;
constexpr int kRound = 50000;

// STRIDE 是 shared memory 中每行的元素个数：
//   STRIDE = 32：按列访问时 32 个 lane 落在同一个 bank 上，产生 32 路冲突
//   STRIDE = 33：多补一列，bank 索引随行号轮转，冲突消失
// 这里用 extern __shared__ 演示动态分配的 shared memory，大小在启动时给出。
template <int STRIDE> __global__ void column_sum(float* out) {
    extern __shared__ float tile[];
    int lane = threadIdx.x & 31;
    for (int i = lane; i < kLanes * STRIDE; i += kLanes) {
        tile[i] = 1.0f;
    }
    __syncthreads();

    // 用 4 个独立累加器，让多条访存指令同时在流水线里，冲突才会体现为带宽损失
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (int r = 0; r < kRound; ++r) {
        int col = r & 31;
        // 每个 lane 读不同行的同一列，地址间隔正好是 STRIDE
        acc0 += tile[lane * STRIDE + col];
        acc1 += tile[lane * STRIDE + ((col + 8) & 31)];
        acc2 += tile[lane * STRIDE + ((col + 16) & 31)];
        acc3 += tile[lane * STRIDE + ((col + 24) & 31)];
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc0 + acc1 + acc2 + acc3;
}

template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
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
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, kLanes * sizeof(float)));

    // 同一个 kernel 模板，只改 dynamic shared memory 的字节数
    const float conflict_ms = time_ms([&] {
        column_sum<32><<<1, kLanes, kLanes * 32 * sizeof(float)>>>(d_out);
    });
    const float padded_ms = time_ms([&] {
        column_sum<33><<<1, kLanes, kLanes * 33 * sizeof(float)>>>(d_out);
    });

    std::cout << std::format("STRIDE=32 (32 路冲突): {:.3f} ms\n", conflict_ms);
    std::cout << std::format("STRIDE=33 (无冲突):    {:.3f} ms\n", padded_ms);
    std::cout << std::format("ratio:                 {:.2f}x\n",
                             conflict_ms / padded_ms);

    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
