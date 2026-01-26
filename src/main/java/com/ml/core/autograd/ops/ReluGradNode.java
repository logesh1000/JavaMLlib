package com.ml.core.autograd.ops;

import com.ml.core.autograd.GradNode;
import com.ml.core.backend.gpu.CudaKernels;
import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.storage.CpuStorage;
import com.ml.core.tensor.storage.GpuStorage;

public final class ReluGradNode extends GradNode {

    public ReluGradNode(Tensor x, Tensor out) {
        super(out, x);
    }

    @Override
    public void backward() {
        Tensor x = parents[0];

        if (out.grad instanceof CpuStorage og &&
                x.data instanceof CpuStorage xd &&
                x.grad instanceof CpuStorage xg) {

            for (int i = 0; i < og.data.length; i++) {
                xg.data[i] += xd.data[i] > 0 ? og.data[i] : 0f;
            }
        } else {
            CudaKernels.reluBackward(
                    ((GpuStorage) x.data).ptr,
                    ((GpuStorage) out.grad).ptr,
                    ((GpuStorage) x.grad).ptr,
                    x.shape.size()
            );
        }
    }
}
