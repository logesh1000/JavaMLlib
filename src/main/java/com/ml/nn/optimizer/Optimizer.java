package com.ml.nn.optimizer;

public interface Optimizer {
    double update(double weight, double gradient);
}
