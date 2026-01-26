package com.ml.core.tensor.storage;

import com.ml.core.backend.gpu.CudaRuntime;

import java.lang.foreign.MemorySegment;

public final class GpuStorage implements Storage {
    public final MemorySegment ptr;
    public final int size;
    public GpuStorage(int size) {
        this.size = size;
        this.ptr = CudaRuntime.malloc(size);
    }
    public int size() { return size; }
}
