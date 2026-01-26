package com.ml.core.autograd.ops;

import com.ml.core.autograd.GradNode;
import com.ml.core.backend.gpu.CudaBlas;
import com.ml.core.device.DeviceType;
import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.storage.CpuStorage;
import com.ml.core.tensor.storage.GpuStorage;

import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;

public final class MatMulGradNode extends GradNode {

    private static final ForkJoinPool POOL = ForkJoinPool.commonPool();

    public MatMulGradNode(Tensor A, Tensor B, Tensor out) {
        super(out, A, B);
    }

    @Override
    public void backward() {

        Tensor A = parents[0];
        Tensor B = parents[1];
        Tensor C = out;

        int M = A.shape.dim(0);
        int K = A.shape.dim(1);
        int N = B.shape.dim(1);

        /* ===================== CPU ===================== */
        if (C.device.type() == DeviceType.CPU) {

            float[] Adata = ((CpuStorage) A.data).data;
            float[] Bdata = ((CpuStorage) B.data).data;
            float[] dC    = ((CpuStorage) C.grad).data;

            if (A.requiresGrad) {
                float[] dA = ((CpuStorage) A.grad).data;

                // dA = dC @ B^T  → (M × K)
                POOL.submit(() ->
                        IntStream.range(0, M).parallel().forEach(i -> {
                            int dArow = i * K;
                            int dCrow = i * N;

                            for (int k = 0; k < K; k++) {
                                float sum = 0f;
                                int bRow = k * N;

                                for (int j = 0; j < N; j++) {
                                    sum += dC[dCrow + j] * Bdata[bRow + j];
                                }
                                dA[dArow + k] += sum;
                            }
                        })
                ).join();
            }

            if (B.requiresGrad) {
                float[] dB = ((CpuStorage) B.grad).data;

                // dB = A^T @ dC → (K × N)
                POOL.submit(() ->
                        IntStream.range(0, K).parallel().forEach(k -> {
                            int aCol = k;
                            int dBrow = k * N;

                            for (int j = 0; j < N; j++) {
                                float sum = 0f;
                                for (int i = 0; i < M; i++) {
                                    sum += Adata[i * K + aCol] *
                                            dC[i * N + j];
                                }
                                dB[dBrow + j] += sum;
                            }
                        })
                ).join();
            }

            return;
        }

        /* ===================== CUDA ===================== */
        if (C.device.type() == DeviceType.GPU) {

            CudaBlas.matmulBackward(
                    ((GpuStorage) A.data).ptr,
                    ((GpuStorage) B.data).ptr,
                    ((GpuStorage) C.grad).ptr,
                    ((GpuStorage) A.grad).ptr,
                    ((GpuStorage) B.grad).ptr,
                    M, K, N
            );
        }
    }
}
