"""
Official Benchmark Suite: NanoGEMM (Kernel & Hybrid) vs NumPy on CPU.
Measures latency (microseconds), throughput (GFLOPS), and speedup factor.
"""

import io
import sys
import time
from pathlib import Path
import numpy as np

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

try:
    import nanogemm as ng
except ImportError:
    for p in [Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent]:
        if (p / "nanogemm" / "__init__.py").exists():
            sys.path.insert(0, str(p))
            break
    import nanogemm as ng


def benchmark_size(dim: int, num_iters: int):
    M = N = K = dim
    A = np.random.randn(M, K).astype(np.float32)
    B = np.random.randn(K, N).astype(np.float32)
    C_out = np.empty((M, N), dtype=np.float32)

    for _ in range(min(100, num_iters)):
        np.matmul(A, B, out=C_out)
        ng.matmul(A, B, out=C_out, backend="nanogemm")
        ng.matmul(A, B, out=C_out, backend="auto")

    t0 = time.perf_counter()
    for _ in range(num_iters):
        np.matmul(A, B, out=C_out)
    t_numpy = (time.perf_counter() - t0) / num_iters

    t0 = time.perf_counter()
    for _ in range(num_iters):
        ng.matmul(A, B, out=C_out, backend="nanogemm")
    t_kernel = (time.perf_counter() - t0) / num_iters

    t0 = time.perf_counter()
    for _ in range(num_iters):
        ng.matmul(A, B, out=C_out, backend="auto")
    t_hybrid = (time.perf_counter() - t0) / num_iters

    flops = 2.0 * M * N * K
    route = ng.route_info(M, N, K)["engine"]
    return {
        "dim": f"{dim}x{dim}",
        "numpy_us": t_numpy * 1e6,
        "kernel_us": t_kernel * 1e6,
        "hybrid_us": t_hybrid * 1e6,
        "kernel_speedup": t_numpy / t_kernel,
        "hybrid_speedup": t_numpy / t_hybrid,
        "hybrid_gflops": (flops / t_hybrid) / 1e9,
        "route": route,
    }


def main():
    ng.calibrate()
    print("\n" + "=" * 102)
    print(f"  NanoGEMM v{ng.__version__} Hybrid Benchmark vs NumPy {np.__version__} on CPU")
    print(f"  Microkernel ISA: {ng.get_simd_isa()} | Calibrated Crossover: {ng.get_crossover_ops():,} FLOPs")
    print("=" * 102)

    sizes = [
        (16, 20000),
        (32, 10000),
        (64, 4000),
        (96, 1500),
        (128, 1000),
        (256, 250),
        (512, 50),
    ]

    print(
        f"\n{'Size':<10} | {'NumPy':<10} | {'NG Kernel':<11} | {'NG Hybrid':<11} | "
        f"{'Hybrid Speedup':<16} | {'Route':<8} | {'Hybrid GFLOPS':<13}"
    )
    print("-" * 102)

    for dim, iters in sizes:
        res = benchmark_size(dim, iters)
        sp = res["hybrid_speedup"]
        sp_str = f"{sp:.2f}x (FASTER)" if sp >= 1.05 else f"{sp:.2f}x (PARITY)"
        print(
            f"{res['dim']:<10} | "
            f"{res['numpy_us']:>7.2f} µs | "
            f"{res['kernel_us']:>8.2f} µs | "
            f"{res['hybrid_us']:>8.2f} µs | "
            f"{sp_str:<16} | "
            f"{res['route']:<8} | "
            f"{res['hybrid_gflops']:>10.2f} GFLOPS"
        )

    print("-" * 102)
    print("  Hybrid Mode: uses NanoGEMM SIMD where NumPy is slower, and NumPy BLAS on large dense tensors.")
    print("=" * 102 + "\n")


if __name__ == "__main__":
    main()
