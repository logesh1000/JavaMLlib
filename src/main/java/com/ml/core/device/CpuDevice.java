package com.ml.core.device;

public class CpuDevice implements Device{

    public static final CpuDevice INSTANCE = new CpuDevice();
    @Override
    public DeviceType type() {
        return DeviceType.CPU;
    }
}
