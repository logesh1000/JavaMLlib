package com.ml.nn.core;

import com.ml.nn.loss.LossFunction;
import com.ml.nn.optimizer.Optimizer;

import java.util.ArrayList;
import java.util.List;

public class NeuralNetwork {

    private final List<Layer> layers = new ArrayList<>();
    private final LossFunction lossFunction;

    public NeuralNetwork(LossFunction lossFunction) {
        this.lossFunction = lossFunction;
    }

    public void addLayer(Layer layer) {
        layers.add(layer);
    }

    public double[] predict(double[] input) {
        double[] output = input;
        for (Layer layer : layers) {
            output = layer.forward(output);
        }
        return output;
    }

    public void train(double[] input, double[] target) {
        double[] output = predict(input);

        double[] gradients = new double[output.length];
        for (int i = 0; i < output.length; i++) {
            gradients[i] = lossFunction.derivative(output[i], target[i]);
        }

        for (int i = layers.size() - 1; i >= 0; i--) {
            gradients = layers.get(i).backward(
                    i == 0 ? input : layers.get(i - 1).forward(input),
                    gradients
            );
        }
    }
}
