#include <cuda_runtime.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" {

/* ================= ADD ================= */

__global__ void add_kernel(float* a, float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

EXPORT void add(float* a, float* b, float* out, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add_kernel<<<blocks, threads>>>(a, b, out, n);
}

/* ================= ADD BACKWARD ================= */

__global__ void add_backward_kernel(
    float* gradOut,
    float* gradA,
    float* gradB,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(&gradA[i], gradOut[i]);
        atomicAdd(&gradB[i], gradOut[i]);
    }
}

EXPORT void addBackward(
    float* gradOut,
    float* gradA,
    float* gradB,
    int n
) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add_backward_kernel<<<blocks, threads>>>(gradOut, gradA, gradB, n);
}

/* ================= RELU BACKWARD ================= */

__global__ void relu_backward_kernel(
    float* x,
    float* gradOut,
    float* gradX,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        gradX[i] += (x[i] > 0.0f) ? gradOut[i] : 0.0f;
}

EXPORT void reluBackward(
    float* x,
    float* gradOut,
    float* gradX,
    int n
) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_backward_kernel<<<blocks, threads>>>(x, gradOut, gradX, n);
}

/* ================= FILL ================= */

__global__ void fill_kernel(float* ptr, float value, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ptr[i] = value;
}

EXPORT void fill(float* ptr, float value, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    fill_kernel<<<blocks, threads>>>(ptr, value, n);
}

}