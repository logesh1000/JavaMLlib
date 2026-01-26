package com.ml.core.autograd;

import com.ml.core.tensor.Tensor;

public abstract class GradNode {
    protected final Tensor[] parents;
    protected final Tensor out;

    protected GradNode(Tensor out, Tensor... parents) {
        this.out = out;
        this.parents = parents;
    }

    public abstract void backward();
}