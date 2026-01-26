package com.ml.utils;

import java.lang.foreign.*;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT;

public final class PanamaUtils {

    public static MemorySegment toNative(float[] array, Arena arena) {
        MemorySegment seg = arena.allocate(array.length*JAVA_FLOAT.byteSize(), JAVA_FLOAT.byteAlignment() );
        for (int i = 0; i < array.length; i++) {
            seg.setAtIndex(JAVA_FLOAT, i, array[i]);
        }
        return seg;
    }
}
