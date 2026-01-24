package com.ml.nn.loss;

public class MeanSquaredError implements LossFunction{
    @Override
    public double loss(double predicted, double actual) {
        return Math.pow(predicted - actual, 2);
    }

    @Override
    public double derivative(double predicted, double actual) {
        return 2 * (predicted - actual);
    }
}
