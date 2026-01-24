package com.ml.nn.core;

import com.ml.nn.activation.ActivationFunction;
import com.ml.nn.optimizer.Optimizer;

public class Layer {

    private final Neuron[] neurons;

    public Layer(int inputSize, int neuronCount,
                 ActivationFunction activation, Optimizer optimizer) {
        neurons = new Neuron[neuronCount];
        for (int i = 0; i < neuronCount; i++) {
            neurons[i] = new Neuron(inputSize, activation, optimizer);
        }
    }

    public double[] forward(double[] inputs) {
        double[] outputs = new double[neurons.length];
        for (int i = 0; i < neurons.length; i++) {
            outputs[i] = neurons[i].forward(inputs);
        }
        return outputs;
    }

    public double[] backward(double[] inputs, double[] gradients) {
        double[] inputGradients = new double[inputs.length];

        for (int i = 0; i < neurons.length; i++) {
            double delta = neurons[i].backward(inputs, gradients[i]);
            for (int j = 0; j < inputGradients.length; j++) {
                inputGradients[j] += delta;
            }
        }
        return inputGradients;
    }
}
