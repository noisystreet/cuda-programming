// 归约求和的三种写法：shared memory 树形归约、warp shuffle、原子累加
// 编译运行: make -C examples && ./examples/bin/09_reduction
#include "common.cuh"

#include <cmath>
#include <vector>

constexpr int kBlock = 256;
constexpr int kIters = 3;

// 最朴素的写法：每个线程直接对全局内存做一次原子加。
// 所有线程都争抢同一个地址，串行化严重，只适合元素很少的场景。
__global__ void reduce_atomic(const float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(out, in[idx]);
    }
}

// 经典写法：先让 block 内线程把数据读进 shared memory，
// 再按 1/2、1/4 的步长做树形归约，每轮之间需要 __syncthreads()。
__global__ void reduce_shared(const float* in, float* out, int n) {
    __shared__ float sdata[kBlock];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (idx < n) ? in[idx] : 0.0f;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = sdata[0];
    }
}

// 更快的写法：前 5 轮用 __shfl_down_sync 在寄存器里做 warp 内归约，
// 避免 shared memory 往返和 __syncthreads()；每个 warp 的结果再汇总一次。
__global__ void reduce_shfl(const float* in, float* out, int n) {
    __shared__ float warp_sums[kBlock / 32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float v = (idx < n) ? in[idx] : 0.0f;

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
        if (tid == 0) {
            out[blockIdx.x] = v;
        }
    }
}

// 收尾：用一个 block 把各 block 的部分和再加起来
__global__ void final_reduce(const float* partials, float* out, int count) {
    __shared__ float sdata[kBlock];
    int tid = threadIdx.x;
    float v = 0.0f;
    for (int i = tid; i < count; i += blockDim.x) {
        v += partials[i];
    }
    sdata[tid] = v;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = sdata[0];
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
    const int blocks = (n + kBlock - 1) / kBlock;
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

    auto check = [&](const char* name, float ms) {
        float got = 0.0f;
        CUDA_CHECK(
            cudaMemcpy(&got, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        const double err = std::fabs(got - ref) / ref;
        std::cout << std::format(
            "{:<14} {:8.3f} ms  sum={:.0f}  rel.err={:.2e}\n", name, ms, got,
            err);
    };

    // shared memory 树形归约
    const float shared_ms = time_ms([&] {
        reduce_shared<<<blocks, kBlock>>>(d_in, d_partial, n);
        final_reduce<<<1, kBlock>>>(d_partial, d_out, blocks);
    });
    check("shared", shared_ms);

    // warp shuffle 归约
    const float shfl_ms = time_ms([&] {
        reduce_shfl<<<blocks, kBlock>>>(d_in, d_partial, n);
        final_reduce<<<1, kBlock>>>(d_partial, d_out, blocks);
    });
    check("shfl", shfl_ms);

    // 原子累加，每次都要先把输出清零
    const float atomic_ms = time_ms([&] {
        CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
        reduce_atomic<<<blocks, kBlock>>>(d_in, d_out, n);
    });
    check("atomic", atomic_ms);

    std::cout << std::format("speedup shfl/shared: {:.2f}x\n",
                             shared_ms / shfl_ms);
    std::cout << std::format("speedup shfl/atomic: {:.2f}x\n",
                             atomic_ms / shfl_ms);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
