package com.ml.core.backend.gpu;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;

public final class CudaRuntime {

    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LOOKUP;

    static {
        System.load("C:/Users/91967/Documents/Codes/Java ML/src/main/resources/cuda/javatensor.dll");   // libdlcuda.so / dlcuda.dll
        LOOKUP = SymbolLookup.loaderLookup();
    }

    /* ---------- method handles ---------- */

    private static final MethodHandle CUDA_MALLOC;
    private static final MethodHandle CUDA_FREE;
    private static final MethodHandle CUDA_SYNC;

    static {
        try {
            CUDA_MALLOC = LINKER.downcallHandle(
                    LOOKUP.find("cudaMallocWrapper").orElseThrow(),
                    FunctionDescriptor.of(ADDRESS, JAVA_LONG)
            );

            CUDA_FREE = LINKER.downcallHandle(
                    LOOKUP.find("cudaFreeWrapper").orElseThrow(),
                    FunctionDescriptor.ofVoid(ADDRESS)
            );

            CUDA_SYNC = LINKER.downcallHandle(
                    LOOKUP.find("cudaDeviceSync").orElseThrow(),
                    FunctionDescriptor.ofVoid()
            );

        } catch (Exception e) {
            throw new RuntimeException("Failed to bind CUDA runtime", e);
        }
    }

    private CudaRuntime() {}

    /* ---------- public API ---------- */

    public static MemorySegment malloc(long bytes) {
        try {
            return (MemorySegment) CUDA_MALLOC.invoke(bytes);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void free(MemorySegment ptr) {
        try {
            CUDA_FREE.invoke(ptr);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void synchronize() {
        try {
            CUDA_SYNC.invoke();
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }
}