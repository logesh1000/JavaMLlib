package com.ml.core.backend.cpu;

import java.util.stream.IntStream;

public final class CpuKernels {

    public static void add(float[] a, float[] b, float[] out) {
        IntStream.range(0, out.length).parallel()
                .forEach(i -> out[i] = a[i] + b[i]);
    }

    public static void relu(float[] x, float[] out) {
        IntStream.range(0, x.length).parallel()
                .forEach(i -> out[i] = Math.max(0, x[i]));
    }
}
