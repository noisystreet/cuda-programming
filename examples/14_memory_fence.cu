// 内存栅栏与跨 block 同步：用 __threadfence + atomicInc 在单次 launch
// 内完成归约 编译运行: make -C examples && ./examples/bin/14_memory_fence
#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

constexpr int kBlock = 256;
constexpr int kIters = 20;

// 记录已经写完部分和的 block 数，由 atomicInc 在 gridDim.x - 1 处回绕，自动归零
__device__ unsigned int g_retired = 0;

// warp shuffle + shared memory 的 block 内归约，只有 threadIdx.x == 0 拿到结果
__device__ float block_reduce_sum(float v) {
    __shared__ float warp_sums[kBlock / 32];
    int tid = threadIdx.x;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if ((tid & 31) == 0) {
        warp_sums[tid >> 5] = v;
    }
    __syncthreads();

    if (tid < 32) {
        v = (tid < blockDim.x / 32) ? warp_sums[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
    }
    return v;
}

// 两段式：第一个 kernel 用 grid-stride 让每个 block 产出自己的部分和
__global__ void reduce_partial(const float* in, float* partial, int n) {
    const int stride = blockDim.x * gridDim.x;
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        v += in[i];
    }
    v = block_reduce_sum(v);
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = v;
    }
}

// 两段式：第二个 kernel 把部分和再加一遍
__global__ void reduce_final(const float* partial, float* out, int count) {
    float v = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        v += partial[i];
    }
    v = block_reduce_sum(v);
    if (threadIdx.x == 0) {
        out[0] = v;
    }
}

// 单段式：写完部分和后用 __threadfence() 保证可见，再领号；
// 领到最后一个号的 block 负责收尾，因此只需要一次 launch。
__global__ void reduce_single(const float* in, float* partial, float* out,
                              int n) {
    __shared__ bool am_last;
    const int stride = blockDim.x * gridDim.x;
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        v += in[i];
    }
    v = block_reduce_sum(v);

    if (threadIdx.x == 0) {
        partial[blockIdx.x] = v;
        // 没有这一句，最后一个 block 可能读到别的 block 尚未落盘的部分和
        __threadfence();
        unsigned int ticket = atomicInc(&g_retired, gridDim.x - 1);
        am_last = (ticket == gridDim.x - 1);
    }
    __syncthreads(); // 把 am_last 广播给整个 block

    if (am_last) {
        float sum = 0.0f;
        for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x) {
            sum += partial[i];
        }
        sum = block_reduce_sum(sum);
        if (threadIdx.x == 0) {
            out[0] = sum;
        }
    }
}

// 对同一份输入依次跑多次，取平均耗时
template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < kIters; ++i) {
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

void bench(int n, int blocks) {
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);

    std::vector<float> h_in(static_cast<size_t>(n));
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = 1.0f + static_cast<float>(i % 7) * 0.5f;
    }
    double ref = 0.0;
    for (float v : h_in) {
        ref += v;
    }

    float* d_in = nullptr;
    float* d_partial = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(
        cudaMalloc(&d_partial, static_cast<size_t>(blocks) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    auto rel_err = [&] {
        float got = 0.0f;
        CUDA_CHECK(
            cudaMemcpy(&got, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        return std::fabs(got - ref) / ref;
    };

    const float two_ms = time_ms([&] {
        reduce_partial<<<blocks, kBlock>>>(d_in, d_partial, n);
        reduce_final<<<1, kBlock>>>(d_partial, d_out, blocks);
    });
    const double err_two = rel_err();

    const float single_ms = time_ms(
        [&] { reduce_single<<<blocks, kBlock>>>(d_in, d_partial, d_out, n); });
    const double err_single = rel_err();

    std::cout << std::format(
        "n={:<9} two-kernel {:8.4f} ms (err {:.1e})  single {:8.4f} ms (err "
        "{:.1e})  speedup {:.2f}x\n",
        n, two_ms, err_two, single_ms, err_single, two_ms / single_ms);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_out));
}

int main() {
    // grid 固定为同时驻留的 block 数：block 越少，单段式的 fence 和原子开销越小
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, reduce_partial, kBlock, 0));
    const int blocks = prop.multiProcessorCount * blocks_per_sm;

    std::cout << std::format("device: {}, {} SMs, blocks: {}\n", prop.name,
                             prop.multiProcessorCount, blocks);

    // 长 kernel：省下的那次 launch 被计算时间掩盖，两者基本持平
    bench(1 << 24, blocks);
    // 短 kernel：launch 开销占比上升，单段式的优势才体现出来
    bench(1 << 20, blocks);
    return 0;
}
