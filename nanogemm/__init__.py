"""
NanoGEMM: Minimalist, bare-metal SIMD & Assembly Matrix Multiplication Engine.
"""

__version__ = "0.4.1"

from nanogemm.core import (
    np,
    matmul,
    sgemm,
    bmm,
    matmul_int8,
    quantized_matmul,
    get_simd_isa,
    set_backend,
    get_backend,
    score_batch,
    matmul_flat,
    is_available,
    has_numpy,
    numpy_version,
    calibrate,
    route_info,
    get_crossover_ops,
    set_crossover_ops,
    accelerate_numpy,
    restore_numpy,
    is_numpy_accelerated,
    accelerated_numpy,
)
from nanogemm.mcp_server import NanoGEMMMCPServer

numpy = np

__all__ = [
    "np",
    "numpy",
    "matmul",
    "sgemm",
    "bmm",
    "matmul_int8",
    "quantized_matmul",
    "get_simd_isa",
    "set_backend",
    "get_backend",
    "score_batch",
    "matmul_flat",
    "is_available",
    "has_numpy",
    "numpy_version",
    "calibrate",
    "route_info",
    "get_crossover_ops",
    "set_crossover_ops",
    "accelerate_numpy",
    "restore_numpy",
    "is_numpy_accelerated",
    "accelerated_numpy",
    "NanoGEMMMCPServer",
    "__version__",
]
