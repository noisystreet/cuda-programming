// warp 级原语：ballot / match_any / popc / ffs 实现 warp 聚合原子加，shfl
// 实现前缀和 编译运行: make -C examples && ./examples/bin/15_warp_primitives
#include "common.cuh"

#include <vector>

constexpr int kBlock = 256;
// bin 数刻意取小，让同一 warp 内的线程更容易命中同一个 bin
constexpr int kBins = 8;
constexpr int kIters = 10;
constexpr int kBlocks = 1024;

// 每个线程直接对全局直方图做一次原子加，同一 warp 内的命中会互相排队
__global__ void hist_naive(const int* in, int* hist, int n) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        atomicAdd(&hist[in[i] & (kBins - 1)], 1);
    }
}

// 先用 __match_any_sync 找出 warp 内命中同一个 bin 的 lane，
// 只让其中的 leader 用原子加提交总数，把 32 次原子加压缩成 1 次
__global__ void hist_warp_agg(const int* in, int* hist, int n) {
    const int stride = blockDim.x * gridDim.x;
    // 循环条件是 block 内统一的，所有 lane 都会参与下面的 warp 原语
    for (int base = blockIdx.x * blockDim.x; base < n; base += stride) {
        int i = base + threadIdx.x;
        bool valid = i < n;
        // mask 记录本轮真正参与的 lane，volta 之后必须显式传入
        unsigned int mask = __ballot_sync(0xffffffffu, valid);
        int bin = valid ? (in[i] & (kBins - 1)) : -1;

        unsigned int peers = 0;
        if (valid) {
            peers = __match_any_sync(mask, bin);
        }
        // __ffs 返回 1-based 的最低置位，减一即 leader 的 lane 号
        int leader = __ffs(peers) - 1;
        if ((threadIdx.x & 31) == leader) {
            atomicAdd(&hist[bin], __popc(peers));
        }
    }
}

// 用 __shfl_up_sync 做 warp 内前缀和，block 固定 32 线程时 block 就是一个 warp
__global__ void warp_prefix_sum(const int* in, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int v = (i < n) ? in[i] : 0;
    for (int offset = 1; offset < 32; offset <<= 1) {
        int nv = __shfl_up_sync(0xffffffffu, v, offset);
        if ((threadIdx.x & 31) >= offset) {
            v += nv;
        }
    }
    if (i < n) {
        out[i] = v;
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
    // 故意不取 block 的整数倍，让最后一个 warp 只有部分 lane 有效
    const int n = (1 << 24) + 12345;
    const size_t bytes = static_cast<size_t>(n) * sizeof(int);

    std::vector<int> h_in(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        h_in[i] = (i * 2654435761u) & 0xffff;
    }
    std::vector<int> h_ref(kBins, 0);
    for (int v : h_in) {
        ++h_ref[v & (kBins - 1)];
    }

    int* d_in = nullptr;
    int* d_hist = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_hist, kBins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    std::vector<int> h_hist(kBins, 0);
    auto check = [&](const char* name, float ms) {
        CUDA_CHECK(cudaMemcpy(h_hist.data(), d_hist, kBins * sizeof(int),
                              cudaMemcpyDeviceToHost));
        bool ok = (h_hist == h_ref);
        std::cout << std::format("{:<14} {:8.3f} ms  verify={}\n", name, ms,
                                 ok ? "PASS" : "FAIL");
        return ok;
    };

    bool ok = true;

    // 先单独跑一次，校验结果；再计时
    CUDA_CHECK(cudaMemset(d_hist, 0, kBins * sizeof(int)));
    hist_naive<<<kBlocks, kBlock>>>(d_in, d_hist, n);
    CUDA_CHECK_LAST();
    const float naive_ms = time_ms([&] {
        CUDA_CHECK(cudaMemset(d_hist, 0, kBins * sizeof(int)));
        hist_naive<<<kBlocks, kBlock>>>(d_in, d_hist, n);
    });
    ok &= check("hist-naive", naive_ms);

    CUDA_CHECK(cudaMemset(d_hist, 0, kBins * sizeof(int)));
    hist_warp_agg<<<kBlocks, kBlock>>>(d_in, d_hist, n);
    CUDA_CHECK_LAST();
    const float agg_ms = time_ms([&] {
        CUDA_CHECK(cudaMemset(d_hist, 0, kBins * sizeof(int)));
        hist_warp_agg<<<kBlocks, kBlock>>>(d_in, d_hist, n);
    });
    ok &= check("hist-warp-agg", agg_ms);

    std::cout << std::format("speedup agg/naive: {:.2f}x\n", naive_ms / agg_ms);

    // 前缀和：block 固定 32 线程，因此每个 block 正好是一个 warp
    const int n_scan = 1 << 20;
    const size_t scan_bytes = static_cast<size_t>(n_scan) * sizeof(int);
    std::vector<int> h_scan_in(n_scan);
    for (int i = 0; i < n_scan; ++i) {
        h_scan_in[i] = i % 5;
    }
    int* d_scan_in = nullptr;
    int* d_scan_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scan_in, scan_bytes));
    CUDA_CHECK(cudaMalloc(&d_scan_out, scan_bytes));
    CUDA_CHECK(cudaMemcpy(d_scan_in, h_scan_in.data(), scan_bytes,
                          cudaMemcpyHostToDevice));
    warp_prefix_sum<<<(n_scan + 31) / 32, 32>>>(d_scan_in, d_scan_out, n_scan);
    CUDA_CHECK_LAST();

    std::vector<int> h_scan_out(n_scan);
    CUDA_CHECK(cudaMemcpy(h_scan_out.data(), d_scan_out, scan_bytes,
                          cudaMemcpyDeviceToHost));
    bool scan_ok = true;
    int running = 0;
    for (int i = 0; i < n_scan; ++i) {
        running = (i % 32 == 0) ? h_scan_in[i] : running + h_scan_in[i];
        if (h_scan_out[i] != running) {
            scan_ok = false;
            break;
        }
    }
    std::cout << std::format("warp-prefix-sum  verify={}\n",
                             scan_ok ? "PASS" : "FAIL");
    ok &= scan_ok;

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_scan_in));
    CUDA_CHECK(cudaFree(d_scan_out));
    return ok ? 0 : 1;
}
