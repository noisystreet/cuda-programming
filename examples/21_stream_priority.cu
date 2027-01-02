// 流优先级与跨流 event 依赖：两个流各自跑满 GPU，比完成时间；
// 再用 event + cudaStreamWaitEvent 建立跨流依赖，不做主机侧同步也保证顺序
// 编译运行: make -C examples && ./examples/bin/21_stream_priority
#include "common.cuh"

#include <vector>

constexpr int kBlock = 256;
constexpr int kIters = 8;
constexpr int kRepeats = 4000;

// 每个线程做固定次数的浮点运算，工作量与数据无关，便于观察调度顺序
__global__ void spin_kernel(float* out, int repeats) {
    float x = static_cast<float>(threadIdx.x) * 1e-6f;
    for (int i = 0; i < repeats; ++i) {
        x = x * 1.000001f + 1e-7f;
    }
    if (threadIdx.x == 0) {
        atomicAdd(out, x);
    }
}

// 跨流依赖：本 kernel 读到的必须是上游 kernel 写好的数据
__global__ void check_kernel(const int* in, int* flag, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (in[i] != i * 2) {
            atomicExch(flag, 0); // 读到旧数据
        }
    }
}

__global__ void produce_kernel(int* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = i * 2;
    }
}

int main() {
    bool ok = true;
    int sm_count = 0;
    CUDA_CHECK(
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));

    // 1. 跨流 event 依赖：produce 在 s1，check 在 s2，中间只靠 event 传递顺序
    {
        const int n = 1 << 20;
        int* d_data = nullptr;
        int* d_flag = nullptr;
        CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_flag, sizeof(int)));
        const int host_ok = 1;
        CUDA_CHECK(
            cudaMemcpy(d_flag, &host_ok, sizeof(int), cudaMemcpyHostToDevice));

        cudaStream_t s1 = nullptr;
        cudaStream_t s2 = nullptr;
        CUDA_CHECK(cudaStreamCreate(&s1));
        CUDA_CHECK(cudaStreamCreate(&s2));
        cudaEvent_t ready = nullptr;
        // 只用来传递顺序的 event 不需要计时，用 DisableTiming 更轻量
        CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

        produce_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, s1>>>(d_data, n);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaEventRecord(ready, s1));
        // s2 等 s1 的事件，而不是等整个设备
        CUDA_CHECK(cudaStreamWaitEvent(s2, ready, 0));
        check_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, s2>>>(d_data,
                                                                   d_flag, n);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaStreamSynchronize(s2));

        int flag = 0;
        CUDA_CHECK(
            cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
        std::cout << std::format("cross-stream event dep verify={}\n",
                                 flag == 1 ? "PASS" : "FAIL");
        ok &= (flag == 1);

        CUDA_CHECK(cudaEventDestroy(ready));
        CUDA_CHECK(cudaStreamDestroy(s1));
        CUDA_CHECK(cudaStreamDestroy(s2));
        CUDA_CHECK(cudaFree(d_data));
        CUDA_CHECK(cudaFree(d_flag));
    }

    // 2. 流优先级：同样的工作量，高优先级流应该更早完成
    {
        int least = 0;
        int greatest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));

        float* d_sum = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));

        cudaStream_t low = nullptr;
        cudaStream_t high = nullptr;
        CUDA_CHECK(
            cudaStreamCreateWithPriority(&low, cudaStreamNonBlocking, least));
        CUDA_CHECK(cudaStreamCreateWithPriority(&high, cudaStreamNonBlocking,
                                                greatest));
        int lo_prio = 0;
        int hi_prio = 0;
        CUDA_CHECK(cudaStreamGetPriority(low, &lo_prio));
        CUDA_CHECK(cudaStreamGetPriority(high, &hi_prio));

        // grid 开到 SM 数的数倍，让两个流真的抢同一批 SM
        const int grid = sm_count * 8;
        cudaEvent_t t0 = nullptr;
        cudaEvent_t t1 = nullptr;
        cudaEvent_t t2 = nullptr;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventCreate(&t2));

        // 先让低优先级流把 GPU 占满，再提交高优先级流
        CUDA_CHECK(cudaEventRecord(t0, low));
        for (int i = 0; i < kIters; ++i) {
            spin_kernel<<<grid, kBlock, 0, low>>>(d_sum, kRepeats);
        }
        for (int i = 0; i < kIters; ++i) {
            spin_kernel<<<grid, kBlock, 0, high>>>(d_sum, kRepeats);
        }
        CUDA_CHECK(cudaEventRecord(t1, low));
        CUDA_CHECK(cudaEventRecord(t2, high));
        CUDA_CHECK_LAST();

        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaEventSynchronize(t2));
        float low_ms = 0.0f;
        float high_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&low_ms, t0, t1));
        CUDA_CHECK(cudaEventElapsedTime(&high_ms, t0, t2));

        float sum = 0.0f;
        CUDA_CHECK(
            cudaMemcpy(&sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
        // 这里只校验计算结果有效（每轮都写入了值），不校验"谁一定先完成"——
        // 优先级是调度偏好，不是硬保证
        const bool sum_ok = (sum > 0.0f);
        std::cout << std::format("priority range {}..{} (low={} high={})\n",
                                 greatest, least, lo_prio, hi_prio);
        std::cout << std::format("low-priority stream  {:7.3f} ms\n", low_ms);
        std::cout << std::format("high-priority stream {:7.3f} ms\n", high_ms);
        std::cout << std::format("priority run verify={}\n",
                                 sum_ok ? "PASS" : "FAIL");
        ok &= sum_ok;

        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        CUDA_CHECK(cudaEventDestroy(t2));
        CUDA_CHECK(cudaStreamDestroy(low));
        CUDA_CHECK(cudaStreamDestroy(high));
        CUDA_CHECK(cudaFree(d_sum));
    }

    std::cout << std::format("overall: {}\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
