package com.ml;

import com.ml.nn.activation.Sigmoid;
import com.ml.nn.core.Layer;
import com.ml.nn.core.NeuralNetwork;
import com.ml.nn.loss.MeanSquaredError;
import com.ml.nn.optimizer.SGD;

public class Main {
    public static void main(String[] args) {
        NeuralNetwork nn = new NeuralNetwork(new MeanSquaredError());
        nn.addLayer(new Layer(2, 2, new Sigmoid(), new SGD(0.05)));
        nn.addLayer(new Layer(2, 1, new Sigmoid(), new SGD(0.05)));

        double[][] inputs = {
                {0, 0},
                {0, 1},
                {1, 0},
                {1, 1}
        };

        double[][] outputs = {
                {0},
                {1},
                {1},
                {0}
        };
        for (int epoch = 0; epoch < 100000; epoch++) {
            for (int i = 0; i < inputs.length; i++) {
                nn.train(inputs[i], outputs[i]);
            }
        }

        for (double[] input : inputs) {
            double[] prediction = nn.predict(input);
            System.out.println(input[0] + " XOR " + input[1] + " = " + prediction[0]);
        }

    }
}