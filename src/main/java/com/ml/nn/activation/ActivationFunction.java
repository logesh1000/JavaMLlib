package com.ml.nn.activation;

public interface ActivationFunction {
    double activate(double x);
    double derivative(double x);
}
    