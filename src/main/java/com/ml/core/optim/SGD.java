package com.ml.core.optim;

import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.storage.CpuStorage;

import java.util.List;

public final class SGD extends Optimizer {

    public SGD(List<Tensor> params, float lr) {
        super(params, lr);
    }

    @Override
    public void step() {
        for (Tensor t : params) {
            if (!t.requiresGrad) continue;

            if (t.data instanceof CpuStorage d &&
                    t.grad instanceof CpuStorage g) {

                for (int i = 0; i < d.data.length; i++) {
                    d.data[i] -= lr * g.data[i];
                    g.data[i] = 0f;
                }
            }
        }
    }
}