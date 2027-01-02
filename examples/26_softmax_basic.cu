// 综合实战第一步：softmax 从「一行一线程」到「一行一 block」
// 编译运行: make -C examples && ./examples/bin/26_softmax_basic [rows]
//
// 这一版在解决什么问题
//   v1 的并行度只有 rows 个线程，一行 1024 个元素的 max / exp /
//   归一化全部由单个 线程串行扫描，rows = 4096 时总共 4096 个线程，铺不满 24 个
//   SM，访存延迟完全 暴露。v2 改成一行一个 block（256 线程）：一行内的元素由
//   block 内 256 个线程 按 stride 并行访问，max 和 sum 两个行内统计量用 block
//   内归约算出。
//
// 数据规模由命令行给出（默认 4096 行，列数固定
// 1024，不暴露成参数以保持可比性）：
//   规模决定瓶颈位置——默认 4096x1024 的输入 + 输出正好 32 MiB，与本机 32 MiB 的
//   L2 同量级，数据基本驻留 L2，折算出的 GB/s 会超过 DRAM 峰值；把行数调到
//   65536（工作集 512 MiB）之后才是 DRAM 受限。同一个优化在两个规模下的收益完全
//   不同，所以规模必须能被读者自己复现。
//
// 访存量假设（v1、v2 完全相同，都是 5 遍访存）
//   第 1 遍 读入求 max          ：1 读
//   第 2 遍 读入求 exp 并累加和 ：1 读 + 1 写（exp 结果写回 global memory）
//   第 3 遍 读入归一化          ：1 读 + 1 写
//   合计 5 遍 × 输入大小（默认 16 MiB）= 83.9 MB（GB/s 按 1 GB = 1e9 B 折算）
//
// 预期瓶颈：两个 kernel 都是纯 memory bound，但 v1 卡在并行度（线程数）而不是
//   带宽，只有 v2 才真正逼近有效带宽。本机理论峰值约 272 GB/s（RTX 4060
//   Laptop），实测可达带宽约 199 GB/s，判据见 28_softmax_vec.cu。
#include "common.cuh"

#include <algorithm>
#include <cfloat>
#include <charconv>
#include <cmath>
#include <optional>
#include <string_view>
#include <vector>

constexpr int kCols = 1024;        // 列数固定，保证各版本逐元素可比
constexpr int kDefaultRows = 4096; // 默认行数（命令行第一个参数可覆盖）
constexpr int kBlock = 256;
constexpr int kWarmup = 3;
constexpr int kIters = 20;
constexpr int kMaxCheckRows = 64; // 抽样校验的行数上限

// 校验阈值：每行元素和与 1 的偏差、与 CPU 参考的最大绝对误差
constexpr double kSumTol = 1e-4;
constexpr double kErrTol = 1e-5;
// v1/v2 的访存遍数，见文件头部的假设说明
constexpr double kPasses = 5.0;

// 解析可选的第一个位置参数：行数（默认 kDefaultRows），列数固定 kCols
std::optional<int> parse_rows(int argc, char** argv) {
    if (argc < 2) {
        return kDefaultRows;
    }
    const std::string_view arg = argv[1];
    long long rows = 0;
    const auto [end, ec] =
        std::from_chars(arg.data(), arg.data() + arg.size(), rows);
    if (ec != std::errc{} || end != arg.data() + arg.size() || rows <= 0 ||
        rows > (1 << 20)) {
        return std::nullopt;
    }
    return static_cast<int>(rows);
}

// 抽样行号：前 32 行 + 后半段均匀间隔的 32 行，确定性、可复现。
// 为什么抽样：rows 可以到 65536（输入 256 MiB），对全部行做 double 参考既慢又占
// 内存，所以「行和 ≈ 1」的检查与 CPU 参考的逐元素比对都只抽最多 kMaxCheckRows
// 行。
std::vector<int> pick_rows(int rows) {
    std::vector<int> idx;
    if (rows <= kMaxCheckRows) {
        for (int r = 0; r < rows; ++r) {
            idx.push_back(r);
        }
        return idx;
    }
    constexpr int kHead = kMaxCheckRows / 2;
    constexpr int kRest = kMaxCheckRows - kHead;
    idx.reserve(kMaxCheckRows);
    for (int r = 0; r < kHead; ++r) {
        idx.push_back(r);
    }
    // 在 [rows/2, rows) 里均匀取点
    for (int k = 0; k < kRest; ++k) {
        const long long r =
            rows / 2 + static_cast<long long>(rows / 2) * k / kRest;
        idx.push_back(static_cast<int>(r));
    }
    return idx;
}

// 确定性输入：三个示例用同一个表达式、同一个下标顺序，保证各版本比较同一份数据
std::vector<float> make_input(int rows) {
    std::vector<float> h(static_cast<size_t>(rows) * kCols);
    for (size_t i = 0; i < h.size(); ++i) {
        h[i] = static_cast<float>((i * 2654435761u) % 2001) / 1000.0f - 1.0f;
    }
    return h;
}

// CPU 参考实现：只对抽样的行计算，全程 double（减最大值 → exp → 除以和）。
// 返回的缓冲按抽样顺序紧凑排列（第 s 行对应 idx[s]）。
std::vector<float> cpu_softmax_rows(const std::vector<float>& h,
                                    const std::vector<int>& idx) {
    std::vector<float> ref(idx.size() * kCols);
    for (size_t s = 0; s < idx.size(); ++s) {
        const size_t src = static_cast<size_t>(idx[s]) * kCols;
        const size_t dst = s * kCols;
        double m = h[src];
        for (int c = 1; c < kCols; ++c) {
            m = std::max(m, static_cast<double>(h[src + c]));
        }
        double sum = 0.0;
        for (int c = 0; c < kCols; ++c) {
            sum += std::exp(static_cast<double>(h[src + c]) - m);
        }
        for (int c = 0; c < kCols; ++c) {
            ref[dst + c] = static_cast<float>(
                std::exp(static_cast<double>(h[src + c]) - m) / sum);
        }
    }
    return ref;
}

// 只把抽样的行拷回主机，避免大 rows 时分配整块 host 缓冲
std::vector<float> fetch_rows(const float* d_out, const std::vector<int>& idx) {
    std::vector<float> out(idx.size() * kCols);
    for (size_t s = 0; s < idx.size(); ++s) {
        const float* src = d_out + static_cast<size_t>(idx[s]) * kCols;
        CUDA_CHECK(cudaMemcpy(out.data() + s * kCols, src,
                              kCols * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return out;
}

// 逐行校验抽样的行：行和与 1 的偏差 < kSumTol，与 CPU 参考的最大绝对误差 <
// kErrTol
bool verify(const char* name, const std::vector<float>& out,
            const std::vector<float>& ref) {
    double max_err = 0.0;
    double max_sum_err = 0.0;
    const size_t n = ref.size() / kCols;
    for (size_t s = 0; s < n; ++s) {
        double sum = 0.0;
        for (int c = 0; c < kCols; ++c) {
            const double v = out[s * kCols + c];
            sum += v;
            max_err = std::max(max_err, std::fabs(v - static_cast<double>(
                                                          ref[s * kCols + c])));
        }
        max_sum_err = std::max(max_sum_err, std::fabs(sum - 1.0));
    }
    const bool ok = (max_err < kErrTol) && (max_sum_err < kSumTol);
    if (!ok) {
        std::cout << std::format(
            "{} FAIL: max|err|={:.3e}, max|rowsum-1|={:.3e}\n", name, max_err,
            max_sum_err);
    }
    return ok;
}

// block 内 max 归约：warp 内用 __shfl_down_sync，跨 warp 只交换一小块 shared
// memory。这里刻意不使用每个元素都过 shared memory 的树形归约写法。
__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float warp_buf[kBlock / 32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps = blockDim.x / 32;

    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (lane == 0) {
        warp_buf[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        v = (lane < warps) ? warp_buf[lane] : -FLT_MAX;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            warp_buf[0] = v;
        }
    }
    __syncthreads();

    const float result = warp_buf[0];
    // warp_buf 会被下一次归约复用，先确保所有线程都读到本轮结果
    __syncthreads();
    return result;
}

// block 内求和归约，结构与 block_reduce_max 相同
__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float warp_buf[kBlock / 32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps = blockDim.x / 32;

    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
        warp_buf[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        v = (lane < warps) ? warp_buf[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            warp_buf[0] = v;
        }
    }
    __syncthreads();

    const float result = warp_buf[0];
    __syncthreads();
    return result;
}

// v1: 一个线程处理一行
__global__ void softmax_thread_per_row(const float* __restrict__ in,
                                       float* __restrict__ out, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float* p = in + static_cast<size_t>(row) * kCols;
    float* q = out + static_cast<size_t>(row) * kCols;

    // 第 1 遍：找行内最大值，避免 exp 溢出
    float m = -FLT_MAX;
    for (int c = 0; c < kCols; ++c) {
        m = fmaxf(m, p[c]);
    }

    // 第 2 遍：求 exp 并累加和，exp 结果直接写回 global memory
    float s = 0.0f;
    for (int c = 0; c < kCols; ++c) {
        const float e = expf(p[c] - m);
        q[c] = e;
        s += e;
    }

    // 第 3 遍：归一化，读回的 q[c] 就是上一遍写出去的 exp 结果
    const float inv = 1.0f / s;
    for (int c = 0; c < kCols; ++c) {
        q[c] *= inv;
    }
}

// v2: 一行一个 block，block 内三阶段归约
__global__ void softmax_block_per_row(const float* __restrict__ in,
                                      float* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* p = in + static_cast<size_t>(row) * kCols;
    float* q = out + static_cast<size_t>(row) * kCols;

    // 第 1 遍：本线程负责的元素里取最大值，再做 block 内归约
    float m = -FLT_MAX;
    for (int c = tid; c < kCols; c += blockDim.x) {
        m = fmaxf(m, p[c]);
    }
    m = block_reduce_max(m);

    // 第 2 遍：求 exp 写回 global memory，同时累加和，再做 block 内归约
    float s = 0.0f;
    for (int c = tid; c < kCols; c += blockDim.x) {
        const float e = expf(p[c] - m);
        q[c] = e;
        s += e;
    }
    s = block_reduce_sum(s);

    // 第 3 遍：归一化。读写的是同一批下标、同一个线程，不需要额外同步
    const float inv = 1.0f / s;
    for (int c = tid; c < kCols; c += blockDim.x) {
        q[c] *= inv;
    }
}

// 先预热 kWarmup 次，再跑 kIters 次取平均耗时
template <typename Launch> float time_ms(Launch launch) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < kWarmup; ++i) {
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
    CUDA_CHECK_LAST();
    return ms / kIters;
}

int main(int argc, char** argv) {
    const std::optional<int> rows_arg = parse_rows(argc, argv);
    if (!rows_arg) {
        std::cout << std::format(
            "用法: {} [rows]，rows 为正整数（默认 {}），列数固定 {}\n", argv[0],
            kDefaultRows, kCols);
        return 1;
    }
    const int rows = *rows_arg;

    const size_t bytes = static_cast<size_t>(rows) * kCols * sizeof(float);
    const double in_mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    const double working_mib = 2.0 * in_mib; // 输入 + 输出
    const double traffic = kPasses * static_cast<double>(bytes);

    const std::vector<float> h_in = make_input(rows);
    const std::vector<int> check_rows = pick_rows(rows);
    const std::vector<float> h_ref = cpu_softmax_rows(h_in, check_rows);

    float* d_in = nullptr;
    float* d_v1 = nullptr;
    float* d_v2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_v1, bytes));
    CUDA_CHECK(cudaMalloc(&d_v2, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    const int grid_v1 = (rows + kBlock - 1) / kBlock;
    const float v1_ms = time_ms(
        [&] { softmax_thread_per_row<<<grid_v1, kBlock>>>(d_in, d_v1, rows); });
    const float v2_ms =
        time_ms([&] { softmax_block_per_row<<<rows, kBlock>>>(d_in, d_v2); });

    const bool ok1 = verify("v1", fetch_rows(d_v1, check_rows), h_ref);
    const bool ok2 = verify("v2", fetch_rows(d_v2, check_rows), h_ref);

    std::cout << std::format("softmax {}x{} fp32 ({:.1f} MiB), v1 {}, v2 {}\n",
                             rows, kCols, working_mib, ok1 ? "PASS" : "FAIL",
                             ok2 ? "PASS" : "FAIL");
    // 带宽统一按「算法访存量 / 耗时」折算，v1/v2 的假设都是 5 遍访存
    std::cout << std::format("{:<18} {:7.3f} ms  {:5.1f} GB/s\n",
                             "v1 thread-per-row", v1_ms,
                             traffic / (v1_ms * 1e-3) / 1e9);
    std::cout << std::format("{:<18} {:7.3f} ms  {:5.1f} GB/s  ({:.1f}x)\n",
                             "v2 block-per-row", v2_ms,
                             traffic / (v2_ms * 1e-3) / 1e9, v1_ms / v2_ms);
    std::cout << std::format(
        "traffic: v1/v2 = 5 passes x {:.1f} MiB = {:.1f} MB\n", in_mib,
        traffic / 1e6);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_v1));
    CUDA_CHECK(cudaFree(d_v2));
    return (ok1 && ok2) ? 0 : 1;
}
