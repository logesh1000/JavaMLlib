package com.ml.nn.core;

import com.ml.nn.activation.ActivationFunction;
import com.ml.nn.optimizer.Optimizer;

import java.util.Random;

public class Neuron {

    private final double[] weights;
    private double bias;
    private final ActivationFunction activation;
    private final Optimizer optimizer;

    private double lastZ;
    private double lastOutput;

    public Neuron(int inputSize, ActivationFunction activation, Optimizer optimizer) {
        this.activation = activation;
        this.optimizer = optimizer;
        this.weights = new double[inputSize];
        Random r = new Random();
        for (int i = 0; i < inputSize; i++) {
            weights[i] = r.nextGaussian();
        }
        bias = r.nextGaussian();
    }

    public double forward(double[] inputs) {
        lastZ = bias;
        for (int i = 0; i < inputs.length; i++) {
            lastZ += weights[i] * inputs[i];
        }
        lastOutput = activation.activate(lastZ);
        return lastOutput;
    }

    public double backward(double[] inputs, double gradient) {
        double delta = gradient * activation.derivative(lastZ);

        for (int i = 0; i < weights.length; i++) {
            weights[i] = optimizer.update(weights[i], delta * inputs[i]);
        }
        bias = optimizer.update(bias, delta);

        return delta;
    }

    public double getOutput() {
        return lastOutput;
    }
}
