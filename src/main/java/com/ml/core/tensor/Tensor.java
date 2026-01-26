package com.ml.core.tensor;


import com.ml.core.autograd.GradNode;
import com.ml.core.device.Device;
import com.ml.core.tensor.storage.Storage;
import com.ml.core.tensor.storage.StorageFactory;

public final class Tensor {

    public final Shape shape;
    public final Device device;
    public final boolean requiresGrad;

    public final Storage data;
    public final Storage grad;

    public GradNode gradNode;

    public Tensor(Shape shape, Device device, boolean requiresGrad) {
        this.shape = shape;
        this.device = device;
        this.requiresGrad = requiresGrad;

        int size = shape.size();
        this.data = StorageFactory.create(device, size);
        this.grad = requiresGrad ? StorageFactory.create(device, size) : null;
    }
}