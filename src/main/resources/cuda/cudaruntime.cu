#include <cuda_runtime.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" {

EXPORT void* cudaMallocWrapper(long bytes) {
    void* ptr = nullptr;
    cudaMalloc(&ptr, bytes);
    return ptr;
}

EXPORT void cudaFreeWrapper(void* ptr) {
    cudaFree(ptr);
}

EXPORT void cudaDeviceSync() {
    cudaDeviceSynchronize();
}

}