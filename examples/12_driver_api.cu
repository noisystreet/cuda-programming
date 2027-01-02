// driver API：显式管理 context / module / function，并在运行时加载 kernel 模块
// 编译运行: make -C examples
//           ./examples/bin/12_driver_api examples/bin/driver_kernel.cubin
#include <cstdlib>
#include <format>
#include <iostream>

#include <cuda.h>

#include <vector>

#define CU_CHECK(call)                                                         \
    do {                                                                       \
        CUresult res__ = (call);                                               \
        if (res__ != CUDA_SUCCESS) {                                           \
            const char* msg__ = nullptr;                                       \
            cuGetErrorString(res__, &msg__);                                   \
            std::cerr << std::format("driver error at {}:{}: {}\n", __FILE__,  \
                                     __LINE__, msg__ ? msg__ : "unknown");     \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

int main(int argc, char** argv) {
    const char* module_path = (argc > 1) ? argv[1] : "bin/driver_kernel.cubin";

    // driver API 需要自己初始化、自己管理上下文，runtime API 里这些是隐式的。
    // 这里用设备的主上下文（primary context），签名在各版本间稳定，也便于和
    // runtime API 共用同一份上下文。
    CU_CHECK(cuInit(0));
    CUdevice dev;
    CU_CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx;
    CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));

    char name[128] = {};
    CU_CHECK(cuDeviceGetName(name, sizeof(name), dev));
    std::cout << std::format("Device: {}\n", name);

    // 加载模块：cubin 是当前架构的 SASS，驱动直接装进去；
    // 也可以传 .ptx，由驱动做 JIT，但要求驱动版本不低于编译它的 toolkit。
    CUmodule mod;
    CU_CHECK(cuModuleLoad(&mod, module_path));
    CUfunction fn;
    CU_CHECK(cuModuleGetFunction(&fn, mod, "scale"));

    const int n = 1 << 20;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    CUdeviceptr d_ptr = 0;
    CU_CHECK(cuMemAlloc(&d_ptr, bytes));

    std::vector<float> h(n, 2.0f);
    CU_CHECK(cuMemcpyHtoD(d_ptr, h.data(), bytes));

    // 参数按 kernel 签名的顺序放进一个 void* 数组，类型必须与 PTX 中的
    // .param 声明一致：这里分别是 .u64 / .u32 / .f32
    const int block = 256;
    const int grid = (n + block - 1) / block;
    int n_arg = n;
    float scale_arg = 3.0f;
    void* args[] = {&d_ptr, &n_arg, &scale_arg};
    CU_CHECK(
        cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, args, nullptr));
    CU_CHECK(cuCtxSynchronize());

    CU_CHECK(cuMemcpyDtoH(h.data(), d_ptr, bytes));
    bool ok = true;
    for (float v : h) {
        if (v != 6.0f) {
            ok = false;
            break;
        }
    }
    std::cout << std::format("scale kernel: {} (n={})\n", ok ? "PASS" : "FAIL",
                             n);

    CU_CHECK(cuMemFree(d_ptr));
    CU_CHECK(cuModuleUnload(mod));
    CU_CHECK(cuDevicePrimaryCtxRelease(dev));
    return ok ? 0 : 1;
}
