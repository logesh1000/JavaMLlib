package com.ml.nn.loss;

public interface LossFunction {
    double loss(double predicted, double actual);
    double derivative(double predicted, double actual);

}
