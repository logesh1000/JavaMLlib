package com.ml.core.autograd.ops;

import com.ml.core.autograd.GradNode;
import com.ml.core.backend.gpu.CudaKernels;
import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.storage.CpuStorage;
import com.ml.core.tensor.storage.GpuStorage;

public final class AddGradNode extends GradNode {

    public AddGradNode(Tensor a, Tensor b, Tensor out) {
        super(out, a, b);
    }

    @Override
    public void backward() {
        Tensor a = parents[0];
        Tensor b = parents[1];

        if (out.grad instanceof CpuStorage og) {
            float[] gradOut = og.data;

            if (a.grad instanceof CpuStorage ag)
                for (int i = 0; i < gradOut.length; i++)
                    ag.data[i] += gradOut[i];

            if (b.grad instanceof CpuStorage bg)
                for (int i = 0; i < gradOut.length; i++)
                    bg.data[i] += gradOut[i];
        }
        else {
            CudaKernels.addBackward(
                    ((GpuStorage) out.grad).ptr,
                    ((GpuStorage) a.grad).ptr,
                    ((GpuStorage) b.grad).ptr,
                    out.shape.size()
            );
        }
    }
}