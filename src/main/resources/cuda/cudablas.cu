#include <cublas_v2.h>
#include <cuda_runtime.h>

static cublasHandle_t handle;
static bool initialized = false;

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" {

/* ---------------- lifecycle ---------------- */

EXPORT void init() {
    if (!initialized) {
        cublasCreate(&handle);
        initialized = true;
    }
}

/* ---------------- forward GEMM ---------------- */

/*
 C = A @ B
 A: M x K
 B: K x N
 C: M x N
*/
EXPORT void matmul(
    float* A,
    float* B,
    float* C,
    int M,
    int K,
    int N
) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // Column-major math handling
    cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N,      // columns of C
        M,      // rows of C
        K,
        &alpha,
        B, N,
        A, K,
        &beta,
        C, N
    );
}

/* ---------------- backward GEMM ---------------- */

/*
 dA = dC @ Bᵀ
 dB = Aᵀ @ dC
*/
EXPORT void matmulBackward(
    float* A,
    float* B,
    float* dC,
    float* dA,
    float* dB,
    int M,
    int K,
    int N
) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // dA = dC @ Bᵀ
    cublasSgemm(
        handle,
        CUBLAS_OP_T,   // Bᵀ
        CUBLAS_OP_N,
        K,
        M,
        N,
        &alpha,
        B, N,
        dC, N,
        &beta,
        dA, K
    );

    // dB = Aᵀ @ dC
    cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_T,   // Aᵀ
        N,
        K,
        M,
        &alpha,
        dC, N,
        A, K,
        &beta,
        dB, N
    );
}

} // extern "C"