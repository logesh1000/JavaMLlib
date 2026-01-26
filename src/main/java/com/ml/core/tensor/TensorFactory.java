package com.ml.core.tensor;

public final class TensorFactory {

    private TensorFactory() {}

    public static Tensor like(Tensor ref) {
        return new Tensor(ref.shape, ref.device, ref.requiresGrad);
    }

    public static Tensor matmulOut(Tensor a, Tensor b) {
        Shape shape = new Shape(a.shape.m(), b.shape.n());
        return new Tensor(shape, a.device, a.requiresGrad || b.requiresGrad);
    }
}
