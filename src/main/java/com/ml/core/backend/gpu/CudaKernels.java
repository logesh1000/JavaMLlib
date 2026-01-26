package com.ml.core.backend.gpu;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;

public final class CudaKernels {

    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LOOKUP = SymbolLookup.loaderLookup();

    private static final MethodHandle ADD;
    private static final MethodHandle ADD_BACKWARD;
    private static final MethodHandle RELU_BACKWARD;
    private static final MethodHandle FILL;

    static {
        try {
            ADD = LINKER.downcallHandle(
                    LOOKUP.find("add").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, ADDRESS, ADDRESS, JAVA_INT
                    )
            );

            ADD_BACKWARD = LINKER.downcallHandle(
                    LOOKUP.find("addBackward").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, ADDRESS, ADDRESS, JAVA_INT
                    )
            );

            RELU_BACKWARD = LINKER.downcallHandle(
                    LOOKUP.find("reluBackward").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, ADDRESS, ADDRESS, JAVA_INT
                    )
            );

            FILL = LINKER.downcallHandle(
                    LOOKUP.find("fill").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, JAVA_FLOAT, JAVA_INT
                    )
            );
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    private CudaKernels() {}

    public static void add(
            MemorySegment a,
            MemorySegment b,
            MemorySegment out,
            int n
    ) {
        try {
            ADD.invoke(a, b, out, n);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void addBackward(
            MemorySegment gradOut,
            MemorySegment gradA,
            MemorySegment gradB,
            int n
    ) {
        try {
            ADD_BACKWARD.invoke(gradOut, gradA, gradB, n);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void reluBackward(
            MemorySegment x,
            MemorySegment gradOut,
            MemorySegment gradX,
            int n
    ) {
        try {
            RELU_BACKWARD.invoke(x, gradOut, gradX, n);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void fill(
            MemorySegment ptr,
            float value,
            int n
    ) {
        try {
            FILL.invoke(ptr, value, n);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }
}