package com.ml.core.backend;

import com.ml.core.tensor.Tensor;

public interface Backend {
    Tensor add(Tensor a, Tensor b);
    Tensor matmul(Tensor a, Tensor b);
}