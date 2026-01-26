package com.ml.core.backend.gpu;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;

public final class CudaBlas {

    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LOOKUP;

    static {
        System.load("C:/Users/91967/Documents/Codes/Java ML/src/main/resources/cuda/javatensor.dll");   // libdlcuda.so / dlcuda.dll
        LOOKUP = SymbolLookup.loaderLookup();
    }
    private static final MethodHandle INIT;
    private static final MethodHandle MATMUL;
    private static final MethodHandle MATMUL_BACKWARD;


    static {
        try {
            INIT = LINKER.downcallHandle(
                    LOOKUP.find("init").orElseThrow(),
                    FunctionDescriptor.ofVoid()
            );

            MATMUL = LINKER.downcallHandle(
                    LOOKUP.find("matmul").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, ADDRESS, ADDRESS,
                            JAVA_INT, JAVA_INT, JAVA_INT
                    )
            );

            MATMUL_BACKWARD = LINKER.downcallHandle(
                    LOOKUP.find("matmulBackward").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, ADDRESS, ADDRESS,
                            ADDRESS, ADDRESS,
                            JAVA_INT, JAVA_INT, JAVA_INT
                    )
            );

            INIT.invoke(); // initialize cuBLAS once
        } catch (Throwable e) {
            throw new RuntimeException(e);
        }
    }

    private CudaBlas() {}

    public static void matmul(
            MemorySegment A,
            MemorySegment B,
            MemorySegment C,
            int M, int K, int N
    ) {
        try {
            MATMUL.invoke(A, B, C, M, K, N);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void matmulBackward(
            MemorySegment A,
            MemorySegment B,
            MemorySegment dC,
            MemorySegment dA,
            MemorySegment dB,
            int M, int K, int N
    ) {
        try {
            MATMUL_BACKWARD.invoke(A, B, dC, dA, dB, M, K, N);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }
}
