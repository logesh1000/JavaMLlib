package com.ml.core.tensor.storage;

public final class CpuStorage implements Storage {
    public final float[] data;
    public CpuStorage(int size) { data = new float[size]; }
    public int size() { return data.length; }
}