// CUDA Graph：把固定序列的 launch 录成图后重放，摊薄主机提交开销
// 编译运行: make -C examples && ./examples/bin/17_cuda_graph
#include "common.cuh"

#include <cmath>
#include <vector>

constexpr int kStage = 8;   // 序列长度：模拟逐层处理
constexpr int kN = 1 << 18; // 每个 stage 处理 256K 个 float
constexpr int kBlock = 256;
constexpr int kReplay = 200;
constexpr float kScale = 1.0001f;

__global__ void scale_add(float* x) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kN; i += stride) {
        x[i] = x[i] * kScale + 1.0f;
    }
}

// 普通方式：逐个提交 kStage 次 launch
void run_direct(float* x, cudaStream_t stream, int repeats) {
    constexpr int grid = 256;
    for (int r = 0; r < repeats; ++r) {
        for (int s = 0; s < kStage; ++s) {
            scale_add<<<grid, kBlock, 0, stream>>>(x);
        }
    }
}

// 图方式：录制一次序列，之后每次只需一次 graph launch
cudaGraphExec_t build_graph(float* x, cudaStream_t stream) {
    constexpr int grid = 256;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int s = 0; s < kStage; ++s) {
        scale_add<<<grid, kBlock, 0, stream>>>(x);
    }
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return exec;
}

double time_ms(void (*body)(float*, cudaStream_t, int), float* x,
               cudaStream_t stream, int repeats) {
    body(x, stream, 1); // 预热
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    body(x, stream, repeats);
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const size_t bytes = static_cast<size_t>(kN) * sizeof(float);
    float* d_direct = nullptr;
    float* d_graph = nullptr;
    CUDA_CHECK(cudaMalloc(&d_direct, bytes));
    CUDA_CHECK(cudaMalloc(&d_graph, bytes));

    std::vector<float> h_init(static_cast<size_t>(kN));
    for (int i = 0; i < kN; ++i) {
        h_init[i] = static_cast<float>(i % 97) * 0.01f;
    }
    CUDA_CHECK(
        cudaMemcpy(d_direct, h_init.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_graph, h_init.data(), bytes, cudaMemcpyHostToDevice));

    // 1. 普通方式：kReplay 轮 × kStage 次 launch
    const double direct_ms = time_ms(run_direct, d_direct, stream, kReplay);

    // 2. 图方式：录制一次，之后每次重放只需一个 graph launch
    cudaGraphExec_t exec = build_graph(d_graph, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(
        cudaMemcpy(d_graph, h_init.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaGraphLaunch(exec, stream)); // 预热
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int r = 0; r < kReplay; ++r) {
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float graph_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&graph_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // 3. 结果校验：两种方式跑一轮，逐元素比较（浮点运算顺序一致，应完全相同）
    CUDA_CHECK(
        cudaMemcpy(d_direct, h_init.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_graph, h_init.data(), bytes, cudaMemcpyHostToDevice));
    run_direct(d_direct, stream, 1);
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_direct(static_cast<size_t>(kN));
    std::vector<float> h_graph(static_cast<size_t>(kN));
    CUDA_CHECK(
        cudaMemcpy(h_direct.data(), d_direct, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(h_graph.data(), d_graph, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < kN; ++i) {
        if (std::fabs(h_direct[i] - h_graph[i]) > 1e-6f) {
            ok = false;
            break;
        }
    }

    const double direct_per_round = direct_ms / kReplay;
    const double graph_per_round = graph_ms / kReplay;
    std::cout << std::format("{} 个 stage × {} 轮\n", kStage, kReplay);
    std::cout << std::format(
        "逐个 launch：{:8.3f} ms，每轮 {:.4f} ms（{} 次 launch）\n", direct_ms,
        direct_per_round, kStage);
    std::cout << std::format(
        "graph 重放  ：{:8.3f} ms，每轮 {:.4f} ms（1 次 graph launch）\n",
        graph_ms, graph_per_round);
    std::cout << std::format(
        "每轮加速比：{:.2f}x；摊到每次 kernel launch：{:.2f} us -> {:.2f} us\n",
        direct_per_round / graph_per_round, direct_per_round * 1000.0 / kStage,
        graph_per_round * 1000.0 / kStage);
    std::cout << std::format("graph verify: {}\n", ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaFree(d_direct));
    CUDA_CHECK(cudaFree(d_graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
