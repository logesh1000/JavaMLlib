package com.ml.core.backend.gpu;


import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;

public final class CudaMemcpy {

    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LOOKUP = SymbolLookup.loaderLookup();

    private static final MethodHandle H2D;
    private static final MethodHandle D2H;

    static {
        try {
            H2D = LINKER.downcallHandle(
                    LOOKUP.find("copyHostToDevice").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, ADDRESS, JAVA_INT
                    )
            );

            D2H = LINKER.downcallHandle(
                    LOOKUP.find("copyDeviceToHost").orElseThrow(),
                    FunctionDescriptor.ofVoid(
                            ADDRESS, ADDRESS, JAVA_INT
                    )
            );
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    private CudaMemcpy() {}

    public static void hostToDevice(
            MemorySegment host,
            MemorySegment device,
            int n
    ) {
        try {
            H2D.invoke(host, device, n);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void deviceToHost(
            MemorySegment device,
            MemorySegment host,
            int n
    ) {
        try {
            D2H.invoke(device, host, n);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }
}

