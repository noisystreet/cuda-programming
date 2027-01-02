// 综合实战第三步：向量化与 warp 级归约
// 编译运行: make -C examples && ./examples/bin/28_softmax_vec [rows]
//
// 这一版在解决什么问题
//   v3 已经把访存量降到 3 遍，但每个线程用标量 float 逐个访问，一次只有 4 字节
//   的访存宽度；block 取 256 线程，一行 1024 个元素由 256 个线程分摊，每个线程
//   只处理 4 个元素，归约的固定开销又被摊到很少的算术上。
//   v4 改用 float4：每线程处理 8 个元素（两个 float4），block 只要 128 线程，
//   正好覆盖 1024 列（128 × 8 = 1024，没有尾部）。归约只做 warp 内
//   __shfl_down_sync，跨 warp 仅用 4 个槽位的 shared memory 交换一次，避免每个
//   元素都过 shared memory。
//
// 数据规模由命令行给出（默认 4096 行，列数固定
// 1024，不暴露成参数以保持可比性）：
//   规模决定瓶颈位置——默认 4096x1024 的输入 + 输出正好 32 MiB，与本机 32 MiB 的
//   L2 同量级，数据基本驻留 L2，v4
//   的收益主要来自更少的访存指令与归约开销；把行数 调到 65536（工作集 512
//   MiB）之后才是 DRAM 受限，v4 相对 v3 的收益会退化到接近
//   1.0x。同一个优化在两个规模下的收益完全不同，所以规模必须能被读者自己复现。
//
// 访存量假设（与 v3 相同，3 遍访存）
//   第 1 遍 读入做 (m, s) 统计         ：1 读
//   第 2 遍 读入求 exp 并归一化写回     ：1 读 + 1 写
//   合计 3 遍 × 输入大小（默认 16 MiB）= 50.3 MB（GB/s 按 1 GB = 1e9 B 折算）
//
// 预期瓶颈：纯 memory
// bound，向量化只减少访存指令数与归约开销，不能突破带宽上限。
//   判据以本机「实测可达带宽」为基准（裸拷贝探针，见 kMeasuredBwGBs），而不是
//   272 GB/s 的理论峰值。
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
constexpr int kBlockV3 = 256;      // v3 的 block 尺寸
constexpr int kBlockV4 = 128;      // v4：128 线程 × 8 元素 = 1024 列
constexpr int kPerThreadV4 = 8;
constexpr int kWarmup = 3;
constexpr int kIters = 20;
constexpr int kMaxCheckRows = 64; // 抽样校验的行数上限

// 校验阈值：每行元素和与 1 的偏差、与 CPU 参考的最大绝对误差
constexpr double kSumTol = 1e-4;
constexpr double kErrTol = 1e-5;
// v3/v4 的访存遍数，见文件头部的假设说明
constexpr double kPasses = 3.0;

// 本机实测可达带宽（GB/s）：裸拷贝探针（256 MB 规模的 D2D copy，读 + 写），
// 实测约 199 GB/s，只有 272 GB/s 理论峰值的 73%。判据以这个实测值为基准。
constexpr double kMeasuredBwGBs = 199.0;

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

// 合并两个 (m, s) 统计对：m' = max(m1, m2)，s' = s1*exp(m1-m') + s2*exp(m2-m')
// 用 -FLT_MAX/0 作为初值时，exp 的自变量是有限的极小负数，下溢到 0，不会产生
// NaN
__device__ __forceinline__ void ms_merge(float& m, float& s, float m2,
                                         float s2) {
    const float m_new = fmaxf(m, m2);
    s = s * expf(m - m_new) + s2 * expf(m2 - m_new);
    m = m_new;
}

// 把一个新元素并入 (m, s)
__device__ __forceinline__ void ms_push(float& m, float& s, float v) {
    const float m_new = fmaxf(m, v);
    s = s * expf(m - m_new) + expf(v - m_new);
    m = m_new;
}

// block 内 (m, s) 归约：warp 内用 shuffle，跨 warp 只用 shared 里的每 warp 一项
// sh_m/sh_s 的长度由调用者按 blockDim.x / 32 声明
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

// v3 的 online 实现：与 27 的 v3 相同，为便于对照复制了一份
__global__ void softmax_online(const float* __restrict__ in,
                               float* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* p = in + static_cast<size_t>(row) * kCols;
    float* q = out + static_cast<size_t>(row) * kCols;

    float m = -FLT_MAX;
    float s = 0.0f;
    for (int c = tid; c < kCols; c += blockDim.x) {
        ms_push(m, s, p[c]);
    }

    __shared__ float sh_m[kBlockV3 / 32];
    __shared__ float sh_s[kBlockV3 / 32];
    block_reduce_ms(m, s, sh_m, sh_s);

    const float inv = 1.0f / s;
    for (int c = tid; c < kCols; c += blockDim.x) {
        q[c] = expf(p[c] - m) * inv;
    }
}

// v4: float4 向量化 + warp 级归约
// 一行 1024 列 = 256 个 float4；128 个线程各拿两个 float4：
// 下标 tid 与 tid + kBlockV4，相邻线程访问相邻的 float4，访存完全合并
__global__ void softmax_vec4(const float4* __restrict__ in,
                             float4* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4 = kCols / 4; // 一行里的 float4 个数
    const float4* p = in + static_cast<size_t>(row) * n4;
    float4* q = out + static_cast<size_t>(row) * n4;

    const int i0 = tid;
    const int i1 = tid + kBlockV4;
    const float4 a = p[i0];
    const float4 b = p[i1];

    // 第 1 遍：8 个元素（两个 float4）在寄存器里逐个并入局部 (m, s)
    float m = -FLT_MAX;
    float s = 0.0f;
    const float v[kPerThreadV4] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    for (int k = 0; k < kPerThreadV4; ++k) {
        ms_push(m, s, v[k]);
    }

    // 归约：warp 内 shuffle，跨 warp 只交换 4 个 warp 的 (m, s)
    __shared__ float sh_m[kBlockV4 / 32];
    __shared__ float sh_s[kBlockV4 / 32];
    block_reduce_ms(m, s, sh_m, sh_s);

    // 第 2 遍：重新读入一遍（不把 8 个元素留在寄存器里）保持 3 遍访存，
    // 这样与 v3 的带宽口径一致；寄存器常驻只在 cols 恰好一个 block 装得下时成立
    const float inv = 1.0f / s;
    const float4 c = p[i0];
    const float4 d = p[i1];
    q[i0] = make_float4(expf(c.x - m) * inv, expf(c.y - m) * inv,
                        expf(c.z - m) * inv, expf(c.w - m) * inv);
    q[i1] = make_float4(expf(d.x - m) * inv, expf(d.y - m) * inv,
                        expf(d.z - m) * inv, expf(d.w - m) * inv);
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
    float* d_v3 = nullptr;
    float* d_v4 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_v3, bytes));
    CUDA_CHECK(cudaMalloc(&d_v4, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
    // cudaMalloc 的返回值至少 256 字节对齐，可以直接按 float4 解释
    const float4* d_in4 = reinterpret_cast<const float4*>(d_in);
    float4* d_v4_4 = reinterpret_cast<float4*>(d_v4);

    const float v3_ms =
        time_ms([&] { softmax_online<<<rows, kBlockV3>>>(d_in, d_v3); });
    const float v4_ms =
        time_ms([&] { softmax_vec4<<<rows, kBlockV4>>>(d_in4, d_v4_4); });

    const bool ok3 = verify("v3", fetch_rows(d_v3, check_rows), h_ref);
    const bool ok4 = verify("v4", fetch_rows(d_v4, check_rows), h_ref);

    const double v3_gbs = traffic / (v3_ms * 1e-3) / 1e9;
    const double v4_gbs = traffic / (v4_ms * 1e-3) / 1e9;
    const double v4_pct = v4_gbs / kMeasuredBwGBs * 100.0;

    std::cout << std::format("softmax {}x{} fp32 ({:.1f} MiB), v3 {}, v4 {}\n",
                             rows, kCols, working_mib, ok3 ? "PASS" : "FAIL",
                             ok4 ? "PASS" : "FAIL");
    std::cout << std::format("v3 online   {:7.3f} ms  {:5.1f} GB/s\n", v3_ms,
                             v3_gbs);
    std::cout << std::format(
        "v4 float4   {:7.3f} ms  {:5.1f} GB/s  ({:.2f}x)\n", v4_ms, v4_gbs,
        v3_ms / v4_ms);

    // 带宽上限判据：以本机实测可达带宽 kMeasuredBwGBs 为基准。
    // 超过 100% 只有两种解释，按工作集是否装进 L2 区分：
    //   工作集 <= L2：数据常驻 L2，测到的是 L2 带宽；
    //   工作集 > L2 ：3 遍口径把第二次读也算进流量，而同一行的两遍访问会命中
    //                 L1/L2，真实 DRAM 流量更接近 1 读 + 1 写。
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const double l2_mib =
        static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0);
    const bool l2_resident = working_mib <= l2_mib;

    const char* verdict = "仍有优化空间";
    if (v4_pct > 100.0) {
        verdict = l2_resident
                      ? "超过实测可达带宽：工作集未超出 L2，数据常驻 L2"
                      : "超过实测可达带宽：3 遍口径计入的第二遍读命中 L1/L2";
    } else if (v4_pct >= 80.0) {
        verdict = "已接近带宽上限";
    }
    std::cout << std::format(
        "v4 {:.1f} GB/s = {:.1f}% of measured {:.0f} GB/s (L2 {:.1f} MiB) -> "
        "{}\n",
        v4_gbs, v4_pct, kMeasuredBwGBs, l2_mib, verdict);
    std::cout << std::format(
        "traffic: v3/v4 = 3 passes x {:.1f} MiB = {:.1f} MB\n", in_mib,
        traffic / 1e6);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_v3));
    CUDA_CHECK(cudaFree(d_v4));
    return (ok3 && ok4) ? 0 : 1;
}
