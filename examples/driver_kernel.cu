// 供 12_driver_api.cu 加载的 kernel 源码。
// 构建时由 nvcc -ptx 编译成 bin/driver_kernel.ptx，不单独生成可执行文件。
// extern "C" 是为了让 cuModuleGetFunction 能用 "scale" 这个名字找到它。
extern "C" __global__ void scale(float* p, int n, float k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        p[i] = p[i] * k;
    }
}
