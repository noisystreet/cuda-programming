// 综合实战第二步：把两遍统计合成一遍（online softmax）
// 编译运行: make -C examples && ./examples/bin/27_softmax_online [rows]
//
// 这一版在解决什么问题
//   v2 已经是一行一个 block，但统计阶段要读两遍输入（一遍求 max、一遍求 exp
//   与 sum）。softmax 的归一化因子只依赖 (max, sum) 这一对统计量，而这两个量
//   可以用 online 方式在一次读入里同时维护：每来一个新元素就更新 (m, s)。
//   v3 因此在第一遍只读一次输入，把 (m, s) 算完，第二遍读入 + 写回归一化结果。
//
// 数据规模由命令行给出（默认 4096 行，列数固定
// 1024，不暴露成参数以保持可比性）：
//   规模决定瓶颈位置——默认 4096x1024 的输入 + 输出正好 32 MiB，与本机 32 MiB 的
//   L2 同量级，数据基本驻留 L2，此时把 5 遍访存降到 3 遍几乎换不到时间；把行数
//   调到 65536（工作集 512 MiB）之后才是 DRAM 受限，v3 的收益才显现。同一个优化
//   在两个规模下的收益完全不同，所以规模必须能被读者自己复现。
//
// 访存量假设
//   v2（三阶段）：1 读求 max + (1 读 + 1 写) 求 exp 与 sum + (1 读 + 1 写)
//   归一化
//                 = 5 遍 × 输入大小（默认 16 MiB）= 83.9 MB
//   v3（online） ：1 读做统计 + (1 读 + 1 写) 归一化
//                 = 3 遍 × 输入大小（默认 16 MiB）= 50.3 MB
//   GB/s 统一按「算法访存量 / 耗时」折算（1 GB = 1e9 B）
//
// 预期瓶颈：两者都已接近 memory bound，v3 的收益来自把 5 遍访存降到 3 遍，
//   理论加速比上限约 5/3 ≈ 1.67x；代价是每个元素多一次 expf（online 合并时要
//   把已累积的 s 按新的 max 重新缩放），所以在 L2 常驻的小规模上 v3 反而更慢。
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
// 两个版本的访存遍数，见文件头部的假设说明
constexpr double kPassesV2 = 5.0;
constexpr double kPassesV3 = 3.0;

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

// block 内 max 归约：warp 内 __shfl_down_sync，跨 warp 只交换一小块 shared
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

// v2 的三阶段实现：与 26 的 v2 相同，为便于对照复制了一份
__global__ void softmax_block_per_row(const float* __restrict__ in,
                                      float* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* p = in + static_cast<size_t>(row) * kCols;
    float* q = out + static_cast<size_t>(row) * kCols;

    float m = -FLT_MAX;
    for (int c = tid; c < kCols; c += blockDim.x) {
        m = fmaxf(m, p[c]);
    }
    m = block_reduce_max(m);

    float s = 0.0f;
    for (int c = tid; c < kCols; c += blockDim.x) {
        const float e = expf(p[c] - m);
        q[c] = e;
        s += e;
    }
    s = block_reduce_sum(s);

    const float inv = 1.0f / s;
    for (int c = tid; c < kCols; c += blockDim.x) {
        q[c] *= inv;
    }
}

// 合并两个 (m, s) 统计对：m' = max(m1, m2)，s' = s1*exp(m1-m') + s2*exp(m2-m')
// 用 -FLT_MAX/0 作为初值时，exp 的自变量是有限的极小负数，下溢到 0，不会产生
// NaN
__device__ __forceinline__ void ms_merge(float& m, float& s, float m2,
                                         float s2) {
    const float m_new = fmaxf(m, m2);
    s = s * expf(m - m_new) + s2 * expf(m2 - m_new);
    m = m_new;
}

// block 内 (m, s) 归约：warp 内 shuffle 合并，跨 warp 用两块小 shared 数组交换
__device__ __forceinline__ void block_reduce_ms(float& m, float& s, float* sh_m,
                                                float* sh_s) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps = blockDim.x / 32;

    for (int off = 16; off > 0; off >>= 1) {
        const float m2 = __shfl_down_sync(0xffffffffu, m, off);
        const float s2 = __shfl_down_sync(0xffffffffu, s, off);
        ms_merge(m, s, m2, s2);
    }
    if (lane == 0) {
        sh_m[wid] = m;
        sh_s[wid] = s;
    }
    __syncthreads();

    if (wid == 0) {
        m = (lane < warps) ? sh_m[lane] : -FLT_MAX;
        s = (lane < warps) ? sh_s[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            const float m2 = __shfl_down_sync(0xffffffffu, m, off);
            const float s2 = __shfl_down_sync(0xffffffffu, s, off);
            ms_merge(m, s, m2, s2);
        }
        if (lane == 0) {
            sh_m[0] = m;
            sh_s[0] = s;
        }
    }
    __syncthreads();

    m = sh_m[0];
    s = sh_s[0];
}

// v3: 一遍统计，用 online 方式同时维护 max 与 sum
__global__ void softmax_online(const float* __restrict__ in,
                               float* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* p = in + static_cast<size_t>(row) * kCols;
    float* q = out + static_cast<size_t>(row) * kCols;

    // 第 1 遍：输入只读一次，边读边把每个元素并入局部 (m, s)
    float m = -FLT_MAX;
    float s = 0.0f;
    for (int c = tid; c < kCols; c += blockDim.x) {
        const float v = p[c];
        const float m_new = fmaxf(m, v);
        s = s * expf(m - m_new) + expf(v - m_new);
        m = m_new;
    }

    // block 级把每线程的 (m, s) 合并成整行的 (m_row, s_row)
    __shared__ float sh_m[kBlock / 32];
    __shared__ float sh_s[kBlock / 32];
    block_reduce_ms(m, s, sh_m, sh_s);

    // 第 2 遍：重新读入输入，算 exp 并乘上 1/s 写回，不再有中间结果落回 global
    const float inv = 1.0f / s;
    for (int c = tid; c < kCols; c += blockDim.x) {
        q[c] = expf(p[c] - m) * inv;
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
    const double traffic_v2 = kPassesV2 * static_cast<double>(bytes);
    const double traffic_v3 = kPassesV3 * static_cast<double>(bytes);

    const std::vector<float> h_in = make_input(rows);
    const std::vector<int> check_rows = pick_rows(rows);
    const std::vector<float> h_ref = cpu_softmax_rows(h_in, check_rows);

    float* d_in = nullptr;
    float* d_v2 = nullptr;
    float* d_v3 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_v2, bytes));
    CUDA_CHECK(cudaMalloc(&d_v3, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    const float v2_ms =
        time_ms([&] { softmax_block_per_row<<<rows, kBlock>>>(d_in, d_v2); });
    const float v3_ms =
        time_ms([&] { softmax_online<<<rows, kBlock>>>(d_in, d_v3); });

    const bool ok2 = verify("v2", fetch_rows(d_v2, check_rows), h_ref);
    const bool ok3 = verify("v3", fetch_rows(d_v3, check_rows), h_ref);

    std::cout << std::format("softmax {}x{} fp32 ({:.1f} MiB), v2 {}, v3 {}\n",
                             rows, kCols, working_mib, ok2 ? "PASS" : "FAIL",
                             ok3 ? "PASS" : "FAIL");
    // 带宽按各自的算法访存量折算：v2 是 5 遍，v3 只有 3 遍
    std::cout << std::format("v2 三阶段   {:7.3f} ms  {:5.1f} GB/s\n", v2_ms,
                             traffic_v2 / (v2_ms * 1e-3) / 1e9);
    std::cout << std::format(
        "v3 online   {:7.3f} ms  {:5.1f} GB/s  ({:.2f}x)\n", v3_ms,
        traffic_v3 / (v3_ms * 1e-3) / 1e9, v2_ms / v3_ms);
    std::cout << std::format(
        "traffic: v2 = 5 passes x {:.1f} MiB = {:.1f} MB, v3 = 3 passes = "
        "{:.1f} MB\n",
        in_mib, traffic_v2 / 1e6, traffic_v3 / 1e6);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_v2));
    CUDA_CHECK(cudaFree(d_v3));
    return (ok2 && ok3) ? 0 : 1;
}
