package com.ml.core.autograd;

import com.ml.core.backend.gpu.CudaKernels;
import com.ml.core.tensor.Tensor;
import com.ml.core.tensor.storage.CpuStorage;
import com.ml.core.tensor.storage.GpuStorage;
import com.ml.core.tensor.storage.Storage;

import java.util.*;

public final class AutoGradEngine {

    private AutoGradEngine() {}

    public static void backward(Tensor loss) {
        seed(loss);

        List<GradNode> nodes = topoSort(loss);
        Collections.reverse(nodes);

        for (GradNode node : nodes) {
            node.backward();
        }
    }

    private static void seed(Tensor t) {
        if (t.grad instanceof CpuStorage cpu) {
            cpu.data[0] = 1.0f;
        } else if (t.grad instanceof GpuStorage cuda) {
            CudaKernels.fill(cuda.ptr, 1.0f, t.shape.size());
        }
    }

    private static List<GradNode> topoSort(Tensor t) {
        List<GradNode> list = new ArrayList<>();
        Set<GradNode> visited = new HashSet<>();
        dfs(t.gradNode, visited, list);
        return list;
    }

    private static void dfs(GradNode node, Set<GradNode> visited, List<GradNode> list) {
        if (node == null || visited.contains(node)) return;
        visited.add(node);
        for (Tensor parent : node.parents) {
            if (parent.gradNode != null)
                dfs(parent.gradNode, visited, list);
        }
        list.add(node);
    }
}