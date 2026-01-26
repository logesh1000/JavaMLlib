package com.ml.core.backend.cpu;

import com.ml.core.autograd.ops.AddGradNode;
import com.ml.core.autograd.ops.MatMulGradNode;
import com.ml.core.backend.Backend;
import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.TensorFactory;
import com.ml.core.tensor.storage.CpuStorage;

import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;

public final class CpuBackend implements Backend {
    public static final CpuBackend INSTANCE = new CpuBackend();
    private static final ForkJoinPool pool = ForkJoinPool.commonPool();

    @Override
    public Tensor add(Tensor a, Tensor b) {
        Tensor out = TensorFactory.like(a);

        float[] A = ((CpuStorage)a.data).data;
        float[] B = ((CpuStorage)b.data).data;
        float[] O = ((CpuStorage)out.data).data;

        pool.submit(() ->
                IntStream.range(0, A.length).parallel()
                        .forEach(i -> O[i] = A[i] + B[i])
        ).join();

        out.gradNode = new AddGradNode(a, b, out);
        return out;
    }

    @Override
    public Tensor matmul(Tensor a, Tensor b) {

        // Shape checks
        if (a.shape.rank() != 2 || b.shape.rank() != 2)
            throw new IllegalArgumentException("matmul requires 2D tensors");

        if (a.shape.dim(1) != b.shape.dim(0))
            throw new IllegalArgumentException("shape mismatch: "
                    + a.shape.dim(1) + " != " + b.shape.dim(0));

        int M = a.shape.dim(0);
        int K = a.shape.dim(1);
        int N = b.shape.dim(1);

        Tensor out = TensorFactory.matmulOut(a, b);

        float[] A = ((CpuStorage) a.data).data;
        float[] B = ((CpuStorage) b.data).data;
        float[] C = ((CpuStorage) out.data).data;

        /*
         * Parallelize over rows of A / C.
         * This gives:
         * - Good cache locality
         * - No write contention
         * - Scales well with cores
         */
        pool.submit(() ->
                IntStream.range(0, M).parallel().forEach(i -> {
                    int aRow = i * K;
                    int cRow = i * N;

                    for (int j = 0; j < N; j++) {
                        float sum = 0f;
                        int bCol = j;
                        for (int k = 0; k < K; k++) {
                            sum += A[aRow + k] * B[k * N + bCol];
                        }
                        C[cRow + j] = sum;
                    }
                })
        ).join();

        out.gradNode = new MatMulGradNode(a, b, out);
        return out;
    }
}
