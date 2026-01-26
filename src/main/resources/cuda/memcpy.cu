#include <cuda_runtime.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C"
EXPORT void copyHostToDevice(float* host, float* device, int n) {
    cudaMemcpy(device, host, n * sizeof(float), cudaMemcpyHostToDevice);
}

extern "C"
EXPORT void copyDeviceToHost(float* device, float* host, int n) {
    cudaMemcpy(host, device, n * sizeof(float), cudaMemcpyDeviceToHost);
}