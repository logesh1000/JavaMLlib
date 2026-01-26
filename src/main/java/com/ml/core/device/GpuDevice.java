package com.ml.core.device;

import com.ml.core.backend.gpu.CudaRuntime;

public class GpuDevice implements Device{
    public static final GpuDevice INSTANCE = new GpuDevice();
    public DeviceType type() { return DeviceType.GPU; }

    public static void synchronize() {
        CudaRuntime.synchronize();
    }
}
