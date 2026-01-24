package com.ml.nn.optimizer;

public class SGD implements Optimizer{
    private final double learningRate;
    public SGD(double learningRate) {
        this.learningRate = learningRate;
    }
    @Override
    public double update(double weight, double gradient) {
        return weight - learningRate * gradient;
    }

}
