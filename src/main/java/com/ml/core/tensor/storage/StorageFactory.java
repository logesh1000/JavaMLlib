package com.ml.core.tensor.storage;

import com.ml.core.device.Device;

public final class StorageFactory {

    private StorageFactory() {}

    public static Storage create(Device device, int size) {
        return switch (device.type()) {
            case CPU -> new CpuStorage(size);
            case GPU -> new GpuStorage(size);
        };
    }
}