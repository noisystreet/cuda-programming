#pragma once

#include <cstdlib>
#include <format>
#include <iostream>

#include <cuda_runtime.h>

// 统一检查 CUDA runtime API 返回值
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << std::format("CUDA error at {}:{}: {}\n", __FILE__,    \
                                     __LINE__, cudaGetErrorString(err__));     \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// 检查 kernel launch 是否报错（异步 launch 的错误需要单独读取）
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
