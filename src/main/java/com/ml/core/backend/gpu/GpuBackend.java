package com.ml.core.backend.gpu;

import com.ml.core.autograd.ops.AddGradNode;
import com.ml.core.autograd.ops.MatMulGradNode;
import com.ml.core.backend.Backend;
import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.TensorFactory;
import com.ml.core.tensor.storage.GpuStorage;

import java.util.stream.IntStream;

public final class GpuBackend implements Backend {
    public static final GpuBackend INSTANCE = new GpuBackend();

    @Override
    public Tensor add(Tensor a, Tensor b){

        // Shape check
        if (a.shape.size() != b.shape.size())
            throw new IllegalArgumentException("add: shape mismatch");

        Tensor out = TensorFactory.like(a);

        CudaKernels.add(
                ((GpuStorage) a.data).ptr,
                ((GpuStorage) b.data).ptr,
                ((GpuStorage) out.data).ptr,
                a.shape.size()
        );

        out.gradNode = new AddGradNode(a, b, out);
        return out;
    }
    @Override
    public Tensor matmul(Tensor a, Tensor b) {
        Tensor out = TensorFactory.matmulOut(a, b);

        CudaBlas.matmul(
                ((GpuStorage)a.data).ptr,
                ((GpuStorage)b.data).ptr,
                ((GpuStorage)out.data).ptr,
                a.shape.m(), a.shape.k(), b.shape.n()
        );

        out.gradNode = new MatMulGradNode(a, b, out);
        return out;
    }
}
