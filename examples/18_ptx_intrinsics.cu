// 内联 PTX：特殊寄存器读取、shfl 指令与内建函数对照、cp.async 异步拷贝
// 编译运行: make -C examples && ./examples/bin/18_ptx_intrinsics
#include "common.cuh"

#include <algorithm>
#include <vector>

constexpr int kBlock = 256;
constexpr int kBlocks = 64;
constexpr int kIters = 20;

// 读特殊寄存器：%smid（当前 SM 编号）、%clock64（SM 周期计数）、%laneid
__global__ void read_special_regs(unsigned int* smids,
                                  unsigned long long* clocks,
                                  unsigned int* lanes, int n) {
    unsigned int smid;
    unsigned long long clock64;
    unsigned int laneid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(clock64));
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(laneid));

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        smids[i] = smid;
        clocks[i] = clock64;
        lanes[i] = laneid;
    }
}

// 用 inline PTX 的 shfl.sync.down.b32 实现 warp 内归约，
// 与内建函数 __shfl_down_sync 逐位等价（delta 寄存器操作数，clamp 取 0x1f）
__device__ __forceinline__ int shfl_down_ptx(int v, int delta) {
    int out;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(out)
                 : "r"(v), "r"(delta));
    return out;
}

__device__ __forceinline__ int warp_reduce_builtin(int v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_ptx(int v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += shfl_down_ptx(v, offset);
    }
    return v;
}

// 两种写法各算一次，写进两个输出数组，方便主机侧比对
__global__ void warp_sum(const int* in, int* out_builtin, int* out_ptx, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = (i < n) ? in[i] : 0;
    const int a = warp_reduce_builtin(v);
    const int b = warp_reduce_ptx(v);
    if ((threadIdx.x & 31) == 0 && i < n) {
        out_builtin[i >> 5] = a;
        out_ptx[i >> 5] = b;
    }
}

// 用 cp.async 把 global 数据搬进 shared：不等数据落地就能继续发射后续指令。
// 这里单块即搬即用，真实代码会做多阶段流水（见正文）。
__global__ void copy_cpasync(const float4* __restrict__ in,
                             float4* __restrict__ out, int n4) {
    __shared__ float4 buf[kBlock];
    const int stride = blockDim.x * gridDim.x;
    // 循环条件只依赖 blockIdx，block 内所有线程一致，__syncthreads 安全
    for (int base = blockIdx.x * blockDim.x; base < n4; base += stride) {
        const int i = base + threadIdx.x;
        unsigned int saddr = static_cast<unsigned int>(
            __cvta_generic_to_shared(&buf[threadIdx.x]));
        if (i < n4) {
            // "r" 传 32 位 shared 地址，"l" 传 64 位 global 指针，16 字节一次
            asm volatile(
                "cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(saddr),
                "l"(in + i));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (i < n4) {
            out[i] = buf[threadIdx.x];
        }
        __syncthreads();
    }
}

// 对照用的普通拷贝：ld.global 到寄存器再到 shared，最后由 shared 写回 global
__global__ void copy_plain(const float4* __restrict__ in,
                           float4* __restrict__ out, int n4) {
    __shared__ float4 buf[kBlock];
    const int stride = blockDim.x * gridDim.x;
    for (int base = blockIdx.x * blockDim.x; base < n4; base += stride) {
        const int i = base + threadIdx.x;
        if (i < n4) {
            buf[threadIdx.x] = in[i];
        }
        __syncthreads();
        if (i < n4) {
            out[i] = buf[threadIdx.x];
        }
        __syncthreads();
    }
}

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

int main() {
    bool ok = true;

    // 1. 特殊寄存器：laneid 必须等于 threadIdx.x % 32，smid 落在 SM 数量范围内
    {
        const int n = kBlock * kBlocks;
        unsigned int* d_smid = nullptr;
        unsigned long long* d_clock = nullptr;
        unsigned int* d_lane = nullptr;
        CUDA_CHECK(cudaMalloc(&d_smid, n * sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&d_clock, n * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_lane, n * sizeof(unsigned int)));
        read_special_regs<<<kBlocks, kBlock>>>(d_smid, d_clock, d_lane, n);
        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<unsigned int> h_smid(n);
        std::vector<unsigned long long> h_clock(n);
        std::vector<unsigned int> h_lane(n);
        CUDA_CHECK(cudaMemcpy(h_smid.data(), d_smid, n * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_clock.data(), d_clock,
                              n * sizeof(unsigned long long),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lane.data(), d_lane, n * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));

        int sm_count = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count,
                                          cudaDevAttrMultiProcessorCount, 0));
        int clock_khz = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
        bool regs_ok = true;
        std::vector<bool> used(static_cast<size_t>(sm_count), false);
        for (int i = 0; i < n; ++i) {
            if (h_lane[i] != static_cast<unsigned int>(i & 31)) {
                regs_ok = false;
            }
            if (h_smid[i] >= static_cast<unsigned int>(sm_count)) {
                regs_ok = false;
            } else {
                used[h_smid[i]] = true;
            }
        }
        int used_sms = 0;
        for (bool u : used) {
            used_sms += u ? 1 : 0;
        }
        std::cout << std::format("smid: {}/{} SMs used, SM clock {:.1f} MHz, "
                                 "clock64={}, laneid ok={}\n",
                                 used_sms, sm_count,
                                 static_cast<double>(clock_khz) / 1000.0,
                                 h_clock[0], regs_ok ? 1 : 0);
        std::cout << std::format("special-regs    verify={}\n",
                                 regs_ok ? "PASS" : "FAIL");
        ok &= regs_ok;

        CUDA_CHECK(cudaFree(d_smid));
        CUDA_CHECK(cudaFree(d_clock));
        CUDA_CHECK(cudaFree(d_lane));
    }

    // 2. shfl：内建函数与 inline PTX 必须给出完全相同的结果
    {
        const int n = 1 << 20;
        std::vector<int> h_in(n);
        for (int i = 0; i < n; ++i) {
            h_in[i] = i % 7;
        }
        int* d_in = nullptr;
        int* d_builtin = nullptr;
        int* d_ptx = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_builtin, n / 32 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ptx, n / 32 * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(int),
                              cudaMemcpyHostToDevice));
        warp_sum<<<n / kBlock, kBlock>>>(d_in, d_builtin, d_ptx, n);
        CUDA_CHECK_LAST();

        std::vector<int> h_builtin(n / 32);
        std::vector<int> h_ptx(n / 32);
        CUDA_CHECK(cudaMemcpy(h_builtin.data(), d_builtin, n / 32 * sizeof(int),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ptx.data(), d_ptx, n / 32 * sizeof(int),
                              cudaMemcpyDeviceToHost));
        int expected = 0;
        for (int i = 0; i < 32; ++i) {
            expected += h_in[i];
        }
        bool shfl_ok = (h_builtin[0] == expected) && (h_builtin == h_ptx);
        std::cout << std::format(
            "shfl vs builtin verify={} (warp0 sum {}, ref {})\n",
            shfl_ok ? "PASS" : "FAIL", h_builtin[0], expected);
        ok &= shfl_ok;

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_builtin));
        CUDA_CHECK(cudaFree(d_ptx));
    }

    // 3. cp.async：搬 16 字节一块，校验结果并与普通 ld/st 拷贝并排计时
    {
        const int n4 = 1 << 22;
        const size_t bytes = static_cast<size_t>(n4) * sizeof(float4);
        std::vector<float4> h_in(n4);
        for (int i = 0; i < n4; ++i) {
            h_in[i] = make_float4(static_cast<float>(i), -1.0f,
                                  static_cast<float>(i % 13), 0.5f);
        }
        float4* d_in = nullptr;
        float4* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, bytes));
        CUDA_CHECK(cudaMalloc(&d_out, bytes));
        CUDA_CHECK(
            cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

        std::vector<float4> h_out(n4);
        auto run = [&](auto kernel, const char* name) {
            CUDA_CHECK(cudaMemset(d_out, 0, bytes));
            kernel();
            CUDA_CHECK_LAST();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(
                cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
            bool same = true;
            for (int i = 0; i < n4; ++i) {
                if (h_out[i].x != h_in[i].x || h_out[i].y != h_in[i].y ||
                    h_out[i].z != h_in[i].z || h_out[i].w != h_in[i].w) {
                    same = false;
                    break;
                }
            }
            const float ms = time_ms(kernel);
            const double gbps = 2.0 * bytes / (ms * 1e6);
            std::cout << std::format(
                "{:<12} {:7.3f} ms  {:7.1f} GB/s  verify={}\n", name, ms, gbps,
                same ? "PASS" : "FAIL");
            return same;
        };

        ok &= run([&] { copy_cpasync<<<144, kBlock>>>(d_in, d_out, n4); },
                  "cp.async");
        ok &=
            run([&] { copy_plain<<<144, kBlock>>>(d_in, d_out, n4); }, "ld/st");

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
    }

    std::cout << std::format("overall: {}\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
