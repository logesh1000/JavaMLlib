package com.ml.core.tensor;

public final class Shape {
    private final int[] dims;

    public Shape(int... dims) {
        this.dims = dims.clone();
    }

    public int rank() {
        return dims.length;
    }

    public int dim(int i) {
        return dims[i];
    }

    public int size() {
        int s = 1;
        for (int d : dims) s *= d;
        return s;
    }

    // Helpers for matmul
    public int m() { return dims[0]; }
    public int k() { return dims[1]; }
    public int n() { return dims[1]; }

    public int[] raw() {
        return dims.clone();
    }
}