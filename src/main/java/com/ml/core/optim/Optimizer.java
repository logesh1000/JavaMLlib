package com.ml.core.optim;

import com.ml.core.tensor.Tensor;

import java.util.List;

public abstract class Optimizer {
    protected final List<Tensor> params;
    protected final float lr;

    protected Optimizer(List<Tensor> params, float lr) {
        this.params = params;
        this.lr = lr;
    }

    public abstract void step();
}