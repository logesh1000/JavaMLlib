package com.ml;



import com.ml.core.backend.Backend;
import com.ml.core.backend.cpu.CpuBackend;
import com.ml.core.backend.gpu.CudaMemcpy;
import com.ml.core.backend.gpu.GpuBackend;
import com.ml.core.device.CpuDevice;
import com.ml.core.device.GpuDevice;
import com.ml.core.tensor.Shape;
import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.storage.CpuStorage;
import com.ml.core.tensor.storage.GpuStorage;
import com.ml.utils.PanamaUtils;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Random;

public class Main {

    // Utility to fill tensor with random values (CPU only)
    private static void randomFill(Tensor t) {
        float[] data = ((CpuStorage) t.data).data;
        Random r = new Random(42);
        for (int i = 0; i < data.length; i++) {
            data[i] = r.nextFloat();
        }
    }

    // Utility to copy CPU → GPU
    private static Tensor toCuda(Tensor cpuTensor) {
        Tensor gpu = new Tensor(cpuTensor.shape, GpuDevice.INSTANCE, false);
        try (Arena arena = Arena.ofConfined()) {

            float[] hostData = ((CpuStorage) cpuTensor.data).data;

            MemorySegment hostNative =
                    PanamaUtils.toNative(hostData, arena);

            CudaMemcpy.hostToDevice(
                    hostNative,
                    ((GpuStorage) gpu.data).ptr,
                    hostData.length
            );
        }


        return gpu;
    }

    public static void main(String[] args) {

        // Matrix sizes (adjust to see scaling)
        int M = 1024;
        int K = 1024;
        int N = 1024;

        System.out.println("Matrix sizes: "
                + M + " x " + K + "  @  "
                + K + " x " + N);

        /* ================= CPU ================= */

        Tensor A_cpu = new Tensor(new Shape(M, K), CpuDevice.INSTANCE, false);
        Tensor B_cpu = new Tensor(new Shape(K, N), CpuDevice.INSTANCE, false);

        randomFill(A_cpu);
        randomFill(B_cpu);

        Backend cpuBackend = CpuBackend.INSTANCE;

        long cpuStart = System.nanoTime();
        Tensor C_cpu = cpuBackend.matmul(A_cpu, B_cpu);
        long cpuEnd = System.nanoTime();

        double cpuTimeMs = (cpuEnd - cpuStart) / 1e6;

        System.out.printf("CPU matmul time: %.3f ms%n", cpuTimeMs);
        System.out.println(C_cpu);

        /* ================= GPU ================= */

        // Copy inputs to GPU
        Tensor A_gpu = toCuda(A_cpu);
        Tensor B_gpu = toCuda(B_cpu);

        Backend gpuBackend = GpuBackend.INSTANCE;

        // Warm-up (VERY IMPORTANT for fair timing)
        for (int i = 0; i < 3; i++) {
            gpuBackend.matmul(A_gpu, B_gpu);
        }
        GpuDevice.synchronize();

        long gpuStart = System.nanoTime();
        Tensor C_gpu = gpuBackend.matmul(A_gpu, B_gpu);
        GpuDevice.synchronize(); // ensure kernel finished
        long gpuEnd = System.nanoTime();

        double gpuTimeMs = (gpuEnd - gpuStart) / 1e6;

        System.out.printf("GPU matmul time: %.3f ms%n", gpuTimeMs);

        /* ================= SPEEDUP ================= */

        System.out.printf(
                "Speedup (CPU / GPU): %.2fx%n",
                cpuTimeMs / gpuTimeMs
        );
    }
}
