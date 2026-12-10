"""
NanoGEMM: Minimalist, bare-metal SIMD & Assembly Matrix Multiplication Engine.
Zero-overhead CPU microkernels with adaptive hybrid NanoGEMM/NumPy routing.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from nanogemm import _compat_np

try:
    import numpy as _real_np  # type: ignore
    _HAS_REAL_NUMPY = True
    np: Any = _real_np
    _NDARRAY = _real_np.ndarray
    _FLOAT32_DTYPE = _real_np.dtype(_real_np.float32)
    _NP_EMPTY = _real_np.empty
    _NP_MATMUL_ORIG = _real_np.matmul
    _NP_DOT_ORIG = _real_np.dot
except (ImportError, ModuleNotFoundError):
    _real_np = None
    _HAS_REAL_NUMPY = False
    np = _compat_np
    _NDARRAY = None
    _FLOAT32_DTYPE = None
    _NP_EMPTY = None
    _NP_MATMUL_ORIG = None
    _NP_DOT_ORIG = None

# ---------------------------------------------------------------------------
# Fast-Path: Native C-Extension Loader
# ---------------------------------------------------------------------------

_HAS_C_EXT = False
try:
    from nanogemm import _ext  # type: ignore
    _HAS_C_EXT = True
except ImportError:
    try:
        import _ext  # type: ignore
        _HAS_C_EXT = True
    except ImportError:
        _HAS_C_EXT = False

# ---------------------------------------------------------------------------
# Cross-Platform Native Library Loader & Symbol Binder
# Supports: Windows (FASM PE64 DLL), Linux (ELF64 SO), macOS (Mach-O dylib/NEON), Conda
# ---------------------------------------------------------------------------


def _bind_gemm_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind CTypes signatures for hardware-accelerated GEMM microkernels."""
    if hasattr(lib, "nanogemm_matmul"):
        lib.nanogemm_matmul.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.nanogemm_matmul.restype = None

    if hasattr(lib, "nanogemm_sgemm"):
        lib.nanogemm_sgemm.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.nanogemm_sgemm.restype = None

    if hasattr(lib, "nanogemm_simd_isa"):
        lib.nanogemm_simd_isa.argtypes = []
        lib.nanogemm_simd_isa.restype = ctypes.c_char_p

    if hasattr(lib, "nanogemm_bmm"):
        lib.nanogemm_bmm.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
        ]
        # Note: FASM nanogemm64.dll takes (batch, M, N, K, A, B, C, sa, sb, sc),
        # whereas C nanogemm_kernel.c takes (batch, M, N, K, A, sa, B, sb, C, sc).
        # Keep the FASM argtypes signature when loading the FASM binary.
        lib.nanogemm_bmm.restype = None

    if hasattr(lib, "nanogemm_gemm_i8i8i32"):
        lib.nanogemm_gemm_i8i8i32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.nanogemm_gemm_i8i8i32.restype = None

    return lib


def _bind_fasm_bmm(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind FASM-specific nanogemm_bmm and nanogemm_gemm_i8i8i32 signatures."""
    if hasattr(lib, "nanogemm_bmm"):
        lib.nanogemm_bmm.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        lib.nanogemm_bmm.restype = None
    if hasattr(lib, "nanogemm_gemm_i8i8i32"):
        lib.nanogemm_gemm_i8i8i32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.nanogemm_gemm_i8i8i32.restype = None
    return lib


def _find_fasm_library() -> Optional[str]:
    pkg_dir = Path(__file__).resolve().parent
    root_dir = pkg_dir.parent
    is_64bit = sys.maxsize > 2**32

    candidates = []
    if sys.platform.startswith("win"):
        dll_name = "nanogemm64.dll" if is_64bit else "nanogemm32.dll"
        candidates = [
            root_dir / "asm" / dll_name,
            pkg_dir / "asm" / dll_name,
            pkg_dir / dll_name,
            root_dir / "build" / dll_name,
            root_dir / dll_name,
        ]
    elif sys.platform.startswith("linux"):
        so_name = "nanogemm64.so" if is_64bit else "nanogemm32.so"
        candidates = [
            root_dir / "asm" / so_name,
            pkg_dir / "asm" / so_name,
            pkg_dir / so_name,
            root_dir / "build" / so_name,
            root_dir / so_name,
            Path("/usr/local/lib") / so_name,
            Path("/usr/lib") / so_name,
        ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


_fasm_path = _find_fasm_library()
_fasm_lib = None
if _fasm_path:
    try:
        _fasm_lib = _bind_fasm_bmm(_bind_gemm_symbols(ctypes.CDLL(_fasm_path)))
    except Exception:
        _fasm_lib = None


def _find_library() -> Optional[str]:
    pkg_dir = Path(__file__).resolve().parent
    root_dir = pkg_dir.parent

    if sys.platform.startswith("win"):
        names = ["nanogemm.dll", "nanogemm64.dll", "libnanogemm.dll"]
    elif sys.platform == "darwin":
        names = ["libnanogemm.dylib", "nanogemm.dylib"]
    else:
        names = ["libnanogemm.so", "nanogemm.so", "nanogemm64.so"]

    search_dirs = [
        pkg_dir,
        pkg_dir / "asm",
        root_dir / "asm",
        root_dir / "build",
        root_dir,
    ]

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        cp = Path(conda_prefix)
        search_dirs.extend([cp / "lib", cp / "Library" / "bin", cp / "DLLs"])

    search_dirs.extend([
        Path(sys.prefix) / "lib",
        Path(sys.prefix) / "Library" / "bin",
        Path(sys.prefix) / "DLLs",
        Path(sys.prefix) / "bin",
    ])

    for d in search_dirs:
        for name in names:
            p = d / name
            if p.is_file():
                return str(p)

    for name in ("nanogemm", "nanogemm64", "libnanogemm"):
        found = ctypes.util.find_library(name)
        if found:
            return found

    return None


_lib_path = _find_library()
_lib = None
if _lib_path:
    try:
        _lib = _bind_gemm_symbols(ctypes.CDLL(_lib_path))
        if Path(_lib_path).name in ("nanogemm64.dll", "nanogemm32.dll", "nanogemm64.so", "nanogemm32.so"):
            _bind_fasm_bmm(_lib)
    except Exception:
        _lib = None

_native_lib = _fasm_lib or _lib

# ---------------------------------------------------------------------------
# Hybrid Dispatch Configuration & Calibration
# ---------------------------------------------------------------------------

# Default FLOP crossover (2 * M * N * K) up to which NanoGEMM beats OpenBLAS/NumPy.
# ~2,000,000 FLOPs corresponds to ~100x100x100 float32 GEMM on AVX2+FMA.
_DEFAULT_CROSSOVER_OPS = 2_000_000
_CROSSOVER_OPS = _DEFAULT_CROSSOVER_OPS
_ACTIVE_BACKEND = "auto"
_NUMPY_ACCELERATED = False

_VALID_BACKENDS = ("auto", "hybrid", "nanogemm", "fasm", "native", "c", "numpy")


def has_numpy() -> bool:
    """Return True if real external NumPy is installed and active."""
    return _HAS_REAL_NUMPY


def numpy_version() -> str:
    """Return the active NumPy version string (or built-in compat layer identifier)."""
    return _real_np.__version__ if _HAS_REAL_NUMPY else _compat_np.__version__


def get_crossover_ops() -> int:
    """Return the FLOP threshold (2*M*N*K) for hybrid NanoGEMM vs NumPy routing."""
    return _CROSSOVER_OPS


def set_crossover_ops(ops: int) -> None:
    """Set the FLOP threshold (2*M*N*K) below which hybrid mode picks NanoGEMM."""
    global _CROSSOVER_OPS
    if ops < 0:
        raise ValueError("crossover ops must be non-negative")
    _CROSSOVER_OPS = int(ops)


def set_backend(backend: str) -> None:
    """
    Set the execution backend for NanoGEMM.

    Parameters
    ----------
    backend : str
        One of:
        - 'auto' / 'hybrid': Adaptive router (NanoGEMM where faster than NumPy,
          NumPy BLAS where NumPy is faster)
        - 'nanogemm': Always prefer NanoGEMM's native SIMD kernel (C / FASM)
        - 'fasm' / 'native': Hardware-accelerated assembly/SIMD shared library
        - 'c': Compiled C extension with SIMD intrinsics
        - 'numpy': Force NumPy BLAS backend
    """
    global _ACTIVE_BACKEND
    b = backend.lower().strip()
    if b not in _VALID_BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. Choose from {_VALID_BACKENDS}.")
    if b in ("fasm", "native") and _native_lib is None:
        raise RuntimeError("Native SIMD microkernel library not found.")
    if b == "c" and not _HAS_C_EXT:
        raise RuntimeError("C extension is not available.")
    if b == "numpy" and not _HAS_REAL_NUMPY:
        raise RuntimeError("External NumPy is not installed.")
    _ACTIVE_BACKEND = b


def get_backend() -> str:
    """Return the name of the currently active execution backend."""
    return _ACTIVE_BACKEND


def get_simd_isa() -> str:
    """Return the active SIMD instruction set in the compiled microkernel."""
    backend = _ACTIVE_BACKEND
    if backend == "fasm" and _fasm_lib is not None:
        raw = _fasm_lib.nanogemm_simd_isa()
        return raw.decode("utf-8") if raw else "FASM SIMD"
    if backend == "c" and _HAS_C_EXT:
        return _ext.simd_isa()
    if _HAS_C_EXT:
        return _ext.simd_isa()
    if _native_lib is not None and hasattr(_native_lib, "nanogemm_simd_isa"):
        raw = _native_lib.nanogemm_simd_isa()
        return raw.decode("utf-8") if raw else "Native SIMD"
    return "Pure Python Fallback"


def is_available() -> bool:
    """Return True if hardware-accelerated SIMD (C extension or FASM/native library) is available."""
    return (_native_lib is not None) or _HAS_C_EXT


def _has_native_engine() -> bool:
    return _HAS_C_EXT or (_native_lib is not None)


def _should_use_nanogemm_for_shape(
    m: int,
    n: int,
    k: int,
    dtype_str: str = "float32",
    contiguous: bool = True,
) -> Tuple[bool, str]:
    """Decide whether NanoGEMM outperforms NumPy for the given matrix shape and dtype."""
    if not _HAS_REAL_NUMPY:
        return True, "builtin-compat-no-external-numpy"

    if not _has_native_engine():
        return False, "no-native-simd-fallback-to-numpy"

    if dtype_str == "int8":
        return True, "int8-simd-always-faster-than-numpy"

    if dtype_str != "float32":
        return False, f"non-float32-dtype-{dtype_str}-uses-numpy-blas"

    ops = 2 * m * n * k
    if not contiguous and ops > 262_144:
        return False, "non-contiguous-medium-large-avoids-copy-via-numpy"

    if ops <= _CROSSOVER_OPS:
        return True, f"ops({ops})<=crossover({_CROSSOVER_OPS})"

    return False, f"ops({ops})>crossover({_CROSSOVER_OPS})"


def route_info(
    m: int,
    n: int,
    k: int,
    dtype: str = "float32",
    batch: int = 1,
) -> Dict[str, Any]:
    """Explain which engine (`nanogemm` vs `numpy`) adaptive mode selects for a shape."""
    use_ng, reason = _should_use_nanogemm_for_shape(m, n, k, dtype_str=dtype, contiguous=True)
    return {
        "engine": "nanogemm" if use_ng else "numpy",
        "ops_per_gemm": 2 * m * n * k,
        "total_ops": 2 * batch * m * n * k,
        "crossover_ops": _CROSSOVER_OPS,
        "has_real_numpy": _HAS_REAL_NUMPY,
        "has_c_ext": _HAS_C_EXT,
        "has_fasm_lib": _fasm_lib is not None,
        "reason": reason,
    }


def calibrate(
    sizes: Tuple[int, ...] = (16, 32, 48, 64, 80, 96, 112, 128, 160),
    iters: int = 150,
) -> int:
    """
    Micro-benchmark NanoGEMM's native kernel against NumPy on the current CPU
    and tune the hybrid crossover threshold automatically.
    """
    global _CROSSOVER_OPS
    if not _HAS_REAL_NUMPY or not _has_native_engine():
        return _CROSSOVER_OPS

    best_ng_ops = 0
    for dim in sizes:
        a = _real_np.random.randn(dim, dim).astype(_real_np.float32)
        b = _real_np.random.randn(dim, dim).astype(_real_np.float32)
        c = _real_np.empty((dim, dim), dtype=_real_np.float32)

        run_iters = max(20, iters if dim <= 64 else iters // 3)
        for _ in range(10):
            _NP_MATMUL_ORIG(a, b, out=c)
            matmul(a, b, out=c, backend="nanogemm")

        t0 = time.perf_counter()
        for _ in range(run_iters):
            _NP_MATMUL_ORIG(a, b, out=c)
        t_np = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(run_iters):
            matmul(a, b, out=c, backend="nanogemm")
        t_ng = time.perf_counter() - t0

        ops = 2 * dim * dim * dim
        if t_ng <= t_np:
            best_ng_ops = ops
        elif best_ng_ops > 0:
            # First size where NumPy takes the lead
            break

    if best_ng_ops > 0:
        _CROSSOVER_OPS = best_ng_ops
    return _CROSSOVER_OPS


def _select_native_2d_backend(m: int, n: int) -> str:
    if _HAS_C_EXT:
        return "c"
    if _native_lib is not None:
        return "fasm" if _fasm_lib is not None else "native"
    return "python"


# ---------------------------------------------------------------------------
# Public Matrix Multiplication API
# ---------------------------------------------------------------------------


def matmul(
    a: Any,
    b: Any,
    out: Optional[Any] = None,
    backend: Optional[str] = None,
    shape: Optional[Tuple[int, int, int]] = None,
) -> Any:
    """
    Multiply two matrices using adaptive hybrid SIMD GEMM / NumPy BLAS.

    In default `'auto'` / `'hybrid'` mode:
    - Uses NanoGEMM's bare-metal C/FASM SIMD microkernel whenever it is faster
      than NumPy (small/medium/skinny matrices, ctypes buffers, nested lists, PyPy).
    - Uses NumPy's multi-threaded BLAS automatically on large dense matrices
      or non-float32 dtypes where NumPy outperforms single-threaded NanoGEMM.
    """
    # 0. Ultra-Fast Hot Path for real NumPy 2D float32 arrays (sub-microsecond overhead)
    if _HAS_REAL_NUMPY and type(a) is _NDARRAY and type(b) is _NDARRAY:
        a_ndim = a.ndim
        b_ndim = b.ndim
        if a_ndim == 2 and b_ndim == 2:
            M, K = a.shape
            K_b, N = b.shape
            if K != K_b:
                raise ValueError(f"Incompatible matrix dimensions: cannot multiply ({M}, {K}) by ({K_b}, {N})")

            if (backend is None and _ACTIVE_BACKEND == "auto") or (
                backend is not None and backend.lower().strip() in ("auto", "hybrid")
            ) or (backend is None and _ACTIVE_BACKEND == "hybrid"):
                if (a.dtype is _FLOAT32_DTYPE or a.dtype == _FLOAT32_DTYPE) and (
                    b.dtype is _FLOAT32_DTYPE or b.dtype == _FLOAT32_DTYPE
                ):
                    if (2 * M * N * K) > _CROSSOVER_OPS:
                        if out is not None:
                            if out.shape != (M, N):
                                raise ValueError(f"out must have shape ({M}, {N}), got {out.shape}")
                            return _NP_MATMUL_ORIG(a, b, out=out)
                        return _NP_MATMUL_ORIG(a, b)
                    if _HAS_C_EXT:
                        try:
                            if out is None:
                                res_out = _NP_EMPTY((M, N), _FLOAT32_DTYPE)
                                _ext.matmul_fast(a, b, res_out)
                                return res_out
                            if type(out) is _NDARRAY and out.shape == (M, N):
                                _ext.matmul_fast(a, b, out)
                                return out
                        except (TypeError, ValueError):
                            pass
                else:
                    if out is not None:
                        if out.shape != (M, N):
                            raise ValueError(f"out must have shape ({M}, {N}), got {out.shape}")
                        return _NP_MATMUL_ORIG(a, b, out=out)
                    return _NP_MATMUL_ORIG(a, b)
            elif (
                (backend is None and _ACTIVE_BACKEND in ("nanogemm", "c"))
                or (backend is not None and backend.lower().strip() in ("nanogemm", "c"))
            ) and _HAS_C_EXT:
                try:
                    if out is None:
                        res_out = _NP_EMPTY((M, N), _FLOAT32_DTYPE)
                        _ext.matmul_fast(a, b, res_out)
                        return res_out
                    if type(out) is _NDARRAY and out.shape == (M, N):
                        _ext.matmul_fast(a, b, out)
                        return out
                except (TypeError, ValueError):
                    pass
        elif a_ndim > 2 or b_ndim > 2:
            return bmm(a, b, out=out, backend=backend)
        else:
            raise ValueError(f"Expected 2D arrays, got a.ndim={a_ndim} and b.ndim={b_ndim}")

    # 1. Zero-Copy CTypes Array FastPath
    if isinstance(a, ctypes.Array) and isinstance(b, ctypes.Array) and shape is not None:
        M, N, K = shape
        if out is None:
            out = (ctypes.c_float * (M * N))()
        if _native_lib is not None and hasattr(_native_lib, "nanogemm_matmul"):
            _native_lib.nanogemm_matmul(M, N, K, ctypes.byref(a), ctypes.byref(b), ctypes.byref(out))
            return out
        for i in range(M):
            for j in range(N):
                s = 0.0
                for k in range(K):
                    s += float(a[i * K + k]) * float(b[k * N + j])
                out[i * N + j] = s
        return out

    # 1. Built-in compat NanoArray or list fallback
    if not (_HAS_REAL_NUMPY and isinstance(a, _real_np.ndarray) and isinstance(b, _real_np.ndarray)):
        # If one side is a real ndarray and the other is a compat/list, coerce if possible
        if _HAS_REAL_NUMPY and (isinstance(a, _real_np.ndarray) or isinstance(b, _real_np.ndarray)):
            if isinstance(a, _compat_np.ndarray):
                a = _real_np.asarray(a.tolist(), dtype=_real_np.float32)
            if isinstance(b, _compat_np.ndarray):
                b = _real_np.asarray(b.tolist(), dtype=_real_np.float32)
            if isinstance(a, list):
                a = _real_np.asarray(a, dtype=_real_np.float32)
            if isinstance(b, list):
                b = _real_np.asarray(b, dtype=_real_np.float32)

    if not (_HAS_REAL_NUMPY and isinstance(a, _real_np.ndarray) and isinstance(b, _real_np.ndarray)):
        if isinstance(a, _compat_np.ndarray) and isinstance(b, _compat_np.ndarray):
            if a.ndim > 2 or b.ndim > 2:
                return bmm(a, b, out=out, backend=backend)
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Expected 2D arrays, got a.ndim={a.ndim} and b.ndim={b.ndim}")
            M, K = a.shape
            K_b, N = b.shape
            if K != K_b:
                raise ValueError(f"Incompatible matrix dimensions: cannot multiply ({M}, {K}) by ({K_b}, {N})")
            a_f32 = a if a.dtype == _compat_np.float32 else a.astype(_compat_np.float32)
            b_f32 = b if b.dtype == _compat_np.float32 else b.astype(_compat_np.float32)
            if out is None:
                out = _compat_np.empty((M, N), dtype=_compat_np.float32)
            if _native_lib is not None and hasattr(_native_lib, "nanogemm_matmul"):
                _native_lib.nanogemm_matmul(M, N, K, a_f32.ctypes.data, b_f32.ctypes.data, out.ctypes.data)
                return out
            for i in range(M):
                for j in range(N):
                    s = 0.0
                    for k in range(K):
                        s += float(a_f32._buf[i * K + k]) * float(b_f32._buf[k * N + j])
                    out._buf[i * N + j] = s
            return out

        if not isinstance(a, list) or not isinstance(b, list):
            raise TypeError("Expected numpy arrays, ctypes arrays, or 2D nested lists")
        if len(a) > 0 and isinstance(a[0], list) and len(a[0]) > 0 and isinstance(a[0][0], list):
            return bmm(a, b, out=out, backend=backend)
        if len(b) > 0 and isinstance(b[0], list) and len(b[0]) > 0 and isinstance(b[0][0], list):
            return bmm(a, b, out=out, backend=backend)

        M = len(a)
        K = len(a[0]) if M > 0 and isinstance(a[0], list) else 0
        K_b = len(b)
        N = len(b[0]) if K_b > 0 and isinstance(b[0], list) else 0
        if K != K_b or K == 0 or N == 0:
            raise ValueError(f"Incompatible matrix dimensions: cannot multiply ({M}, {K}) by ({K_b}, {N})")
        a_flat = [float(x) for row in a for x in row]
        b_flat = [float(x) for row in b for x in row]
        if _native_lib is not None and hasattr(_native_lib, "nanogemm_matmul"):
            c_a = (ctypes.c_float * len(a_flat))(*a_flat)
            c_b = (ctypes.c_float * len(b_flat))(*b_flat)
            c_c = (ctypes.c_float * (M * N))()
            _native_lib.nanogemm_matmul(M, N, K, ctypes.byref(c_a), ctypes.byref(c_b), ctypes.byref(c_c))
            if out is not None and isinstance(out, ctypes.Array):
                ctypes.memmove(ctypes.byref(out), ctypes.byref(c_c), M * N * 4)
                return out
            return [[c_c[i * N + j] for j in range(N)] for i in range(M)]
        res = [[sum(a[i][k] * b[k][j] for k in range(K)) for j in range(N)] for i in range(M)]
        if out is not None and isinstance(out, ctypes.Array):
            for i in range(M):
                for j in range(N):
                    out[i * N + j] = res[i][j]
            return out
        return res

    # 2. Real NumPy FastPath with Hybrid Routing
    if a.ndim > 2 or b.ndim > 2:
        return bmm(a, b, out=out, backend=backend)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got a.ndim={a.ndim} and b.ndim={b.ndim}")

    M, K = a.shape
    K_b, N = b.shape
    if K != K_b:
        raise ValueError(f"Incompatible matrix dimensions: cannot multiply ({M}, {K}) by ({K_b}, {N})")

    chosen_backend = backend.lower().strip() if backend else _ACTIVE_BACKEND

    if chosen_backend in ("auto", "hybrid"):
        is_f32 = a.dtype == _real_np.float32 and b.dtype == _real_np.float32 and (out is None or out.dtype == _real_np.float32)
        contig = a.flags.c_contiguous and b.flags.c_contiguous
        dtype_name = "float32" if is_f32 else str(a.dtype)
        use_ng, _ = _should_use_nanogemm_for_shape(M, N, K, dtype_str=dtype_name, contiguous=contig)
        if not use_ng:
            chosen_backend = "numpy"
        else:
            chosen_backend = _select_native_2d_backend(M, N)
    elif chosen_backend == "nanogemm":
        chosen_backend = _select_native_2d_backend(M, N)

    if chosen_backend == "numpy":
        if out is not None:
            if out.shape != (M, N):
                raise ValueError(f"out must have shape ({M}, {N}), got {out.shape}")
            return _NP_MATMUL_ORIG(a, b, out=out)
        return _NP_MATMUL_ORIG(a, b)

    if not a.flags.c_contiguous or a.dtype != _real_np.float32:
        a = _real_np.ascontiguousarray(a, dtype=_real_np.float32)
    if not b.flags.c_contiguous or b.dtype != _real_np.float32:
        b = _real_np.ascontiguousarray(b, dtype=_real_np.float32)

    if out is None:
        out = _real_np.empty((M, N), dtype=_real_np.float32)
    else:
        if out.shape != (M, N) or out.dtype != _real_np.float32 or not out.flags.c_contiguous:
            raise ValueError(f"out must be contiguous float32 array of shape ({M}, {N})")

    if chosen_backend == "c" and _HAS_C_EXT:
        _ext.matmul_fast(a, b, out)
        return out

    if chosen_backend in ("fasm", "native") and _native_lib is not None and hasattr(_native_lib, "nanogemm_matmul"):
        _native_lib.nanogemm_matmul(M, N, K, a.ctypes.data, b.ctypes.data, out.ctypes.data)
        return out

    if _HAS_C_EXT:
        _ext.matmul_fast(a, b, out)
        return out

    if _native_lib is not None and hasattr(_native_lib, "nanogemm_matmul"):
        _native_lib.nanogemm_matmul(M, N, K, a.ctypes.data, b.ctypes.data, out.ctypes.data)
        return out

    if _HAS_REAL_NUMPY:
        return _NP_MATMUL_ORIG(a, b, out=out)

    raise RuntimeError("NanoGEMM native binary not available. Please compile nanogemm native binary.")


def sgemm(
    a: Any,
    b: Any,
    alpha: float = 1.0,
    beta: float = 0.0,
    c: Optional[Any] = None,
    backend: Optional[str] = None,
) -> Any:
    """
    Standard BLAS SGEMM: C = alpha * (A @ B) + beta * C.
    Uses hybrid NanoGEMM/NumPy routing in 'auto'/'hybrid' mode.
    """
    if not (_HAS_REAL_NUMPY and isinstance(a, _real_np.ndarray) and isinstance(b, _real_np.ndarray)):
        if isinstance(a, _compat_np.ndarray) and isinstance(b, _compat_np.ndarray):
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Expected 2D arrays, got {a.ndim} and {b.ndim}")
            M, K = a.shape
            K_b, N = b.shape
            if K != K_b:
                raise ValueError(f"Dimension mismatch: {a.shape} vs {b.shape}")
            a_f32 = a if a.dtype == _compat_np.float32 else a.astype(_compat_np.float32)
            b_f32 = b if b.dtype == _compat_np.float32 else b.astype(_compat_np.float32)
            if c is None:
                c = _compat_np.zeros((M, N), dtype=_compat_np.float32)
            if _native_lib is not None and hasattr(_native_lib, "nanogemm_sgemm"):
                _native_lib.nanogemm_sgemm(
                    M, N, K, float(alpha),
                    a_f32.ctypes.data, K,
                    b_f32.ctypes.data, N,
                    float(beta),
                    c.ctypes.data, N,
                )
                return c
            res = matmul(a_f32, b_f32)
            if beta == 0.0:
                c[:] = res * alpha
            else:
                c[:] = res * alpha + c * beta
            return c

        if not isinstance(a, list) or not isinstance(b, list):
            raise TypeError("Expected numpy arrays or 2D nested lists")
        M = len(a)
        K = len(a[0]) if M > 0 and isinstance(a[0], list) else 0
        K_b = len(b)
        N = len(b[0]) if K_b > 0 and isinstance(b[0], list) else 0
        if K != K_b or K == 0 or N == 0:
            raise ValueError(f"Incompatible matrix dimensions: ({M}, {K}) vs ({K_b}, {N})")
        a_flat = [float(x) for row in a for x in row]
        b_flat = [float(x) for row in b for x in row]
        if _native_lib is not None and hasattr(_native_lib, "nanogemm_sgemm"):
            c_a = (ctypes.c_float * len(a_flat))(*a_flat)
            c_b = (ctypes.c_float * len(b_flat))(*b_flat)
            if c is not None and isinstance(c, list):
                c_flat = [float(x) for row in c for x in row]
                c_c = (ctypes.c_float * len(c_flat))(*c_flat)
            else:
                c_c = (ctypes.c_float * (M * N))()
            _native_lib.nanogemm_sgemm(
                M, N, K, float(alpha),
                ctypes.byref(c_a), K,
                ctypes.byref(c_b), N,
                float(beta),
                ctypes.byref(c_c), N,
            )
            return [[c_c[i * N + j] for j in range(N)] for i in range(M)]
        res = []
        for i in range(M):
            row = []
            for j in range(N):
                dot = sum(a[i][k] * b[k][j] for k in range(K))
                old_c = c[i][j] if (c and i < len(c) and j < len(c[i])) else 0.0
                row.append(alpha * dot + beta * old_c)
            res.append(row)
        return res

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {a.ndim} and {b.ndim}")

    M, K = a.shape
    K_b, N = b.shape
    if K != K_b:
        raise ValueError(f"Dimension mismatch: {a.shape} vs {b.shape}")

    chosen_backend = backend.lower().strip() if backend else _ACTIVE_BACKEND
    if chosen_backend in ("auto", "hybrid"):
        is_f32 = a.dtype == _real_np.float32 and b.dtype == _real_np.float32 and (c is None or c.dtype == _real_np.float32)
        contig = a.flags.c_contiguous and b.flags.c_contiguous
        use_ng, _ = _should_use_nanogemm_for_shape(M, N, K, dtype_str="float32" if is_f32 else str(a.dtype), contiguous=contig)
        if not use_ng:
            chosen_backend = "numpy"
        else:
            chosen_backend = _select_native_2d_backend(M, N)
    elif chosen_backend == "nanogemm":
        chosen_backend = _select_native_2d_backend(M, N)

    if chosen_backend == "numpy":
        if c is None:
            c = _real_np.zeros((M, N), dtype=_real_np.float32)
        elif c.shape != (M, N):
            raise ValueError(f"c must have shape ({M}, {N})")
        if alpha == 1.0 and beta == 0.0:
            return _NP_MATMUL_ORIG(a, b, out=c)
        ab = _NP_MATMUL_ORIG(a, b)
        if beta == 0.0:
            _real_np.multiply(ab, alpha, out=c)
        else:
            c[:] = alpha * ab + beta * c
        return c

    if not a.flags.c_contiguous or a.dtype != _real_np.float32:
        a = _real_np.ascontiguousarray(a, dtype=_real_np.float32)
    if not b.flags.c_contiguous or b.dtype != _real_np.float32:
        b = _real_np.ascontiguousarray(b, dtype=_real_np.float32)

    if c is None:
        c = _real_np.zeros((M, N), dtype=_real_np.float32)
    else:
        if c.shape != (M, N) or c.dtype != _real_np.float32 or not c.flags.c_contiguous:
            raise ValueError(f"c must be contiguous float32 array of shape ({M}, {N})")

    if chosen_backend in ("fasm", "native") and _native_lib is not None and hasattr(_native_lib, "nanogemm_sgemm"):
        _native_lib.nanogemm_sgemm(
            M, N, K, float(alpha),
            a.ctypes.data, K,
            b.ctypes.data, N,
            float(beta),
            c.ctypes.data, N,
        )
        return c

    if chosen_backend == "c" and _HAS_C_EXT and hasattr(_ext, "sgemm_fast"):
        _ext.sgemm_fast(a, b, float(alpha), float(beta), c)
        return c

    if _native_lib is not None and hasattr(_native_lib, "nanogemm_sgemm"):
        _native_lib.nanogemm_sgemm(
            M, N, K, float(alpha),
            a.ctypes.data, K,
            b.ctypes.data, N,
            float(beta),
            c.ctypes.data, N,
        )
        return c

    if _HAS_C_EXT and hasattr(_ext, "sgemm_fast"):
        _ext.sgemm_fast(a, b, float(alpha), float(beta), c)
        return c

    res = matmul(a, b, backend=chosen_backend)
    if beta == 0.0:
        _real_np.multiply(res, alpha, out=c)
    else:
        c[:] = alpha * res + beta * c
    return c


def bmm(
    a: Any,
    b: Any,
    out: Optional[Any] = None,
    backend: Optional[str] = None,
) -> Any:
    """
    Batched Matrix Multiplication (BMM) for 3D and 4D tensors.
    Automatically picks NanoGEMM for small/medium per-slice GEMMs and NumPy
    OpenBLAS when per-slice dimensions exceed the hybrid crossover.
    """
    if not (_HAS_REAL_NUMPY and isinstance(a, _real_np.ndarray) and isinstance(b, _real_np.ndarray)):
        if isinstance(a, _compat_np.ndarray) and isinstance(b, _compat_np.ndarray):
            if a.ndim == 3 and b.ndim == 3:
                if a.shape[0] != b.shape[0]:
                    raise ValueError(f"Batch dimension mismatch: {a.shape[0]} vs {b.shape[0]}")
                B_dim, M, N = a.shape[0], a.shape[1], b.shape[2]
                if out is None:
                    out = _compat_np.empty((B_dim, M, N), dtype=_compat_np.float32)
                for i in range(B_dim):
                    out[i] = matmul(a[i], b[i], backend=backend)
                return out
            if a.ndim == 2 and b.ndim == 3:
                B_dim, M, N = b.shape[0], a.shape[0], b.shape[2]
                if out is None:
                    out = _compat_np.empty((B_dim, M, N), dtype=_compat_np.float32)
                for i in range(B_dim):
                    out[i] = matmul(a, b[i], backend=backend)
                return out
            if a.ndim == 3 and b.ndim == 2:
                B_dim, M, N = a.shape[0], a.shape[1], b.shape[1]
                if out is None:
                    out = _compat_np.empty((B_dim, M, N), dtype=_compat_np.float32)
                for i in range(B_dim):
                    out[i] = matmul(a[i], b, backend=backend)
                return out
            raise ValueError(f"Unsupported tensor shapes for bmm: {a.shape} and {b.shape}")

        if isinstance(a, list) and isinstance(b, list):
            if len(a) > 0 and isinstance(a[0], list) and len(a[0]) > 0 and isinstance(a[0][0], list):
                if len(b) > 0 and isinstance(b[0], list) and len(b[0]) > 0 and isinstance(b[0][0], list):
                    return [matmul(a[i], b[i], backend=backend) for i in range(len(a))]
                return [matmul(a[i], b, backend=backend) for i in range(len(a))]
            if len(b) > 0 and isinstance(b[0], list) and len(b[0]) > 0 and isinstance(b[0][0], list):
                return [matmul(a, b[i], backend=backend) for i in range(len(b))]
        raise TypeError("Expected numpy arrays or 3D nested lists for bmm")

    orig_shape_a = a.shape
    orig_shape_b = b.shape
    orig_a, orig_b = a, b

    is_4d = False
    out_shape_4d = None
    if a.ndim == 4 and b.ndim == 4:
        if a.shape[0] != b.shape[0] or a.shape[1] != b.shape[1]:
            raise ValueError(f"Leading batch/head dimensions mismatch: {orig_shape_a} vs {orig_shape_b}")
        B_dim, H_dim, M, K = a.shape
        _, _, K_b, N = b.shape
        if K != K_b:
            raise ValueError(f"Inner dimension mismatch: {K} vs {K_b}")
        a = a.reshape(B_dim * H_dim, M, K)
        b = b.reshape(B_dim * H_dim, K, N)
        out_shape_4d = (B_dim, H_dim, M, N)
        is_4d = True

    if a.ndim == 3 and b.ndim == 3:
        if a.shape[0] != b.shape[0]:
            raise ValueError(f"Batch dimension mismatch: {a.shape[0]} vs {b.shape[0]}")
        if a.shape[2] != b.shape[1]:
            raise ValueError(f"Inner dimension mismatch: {a.shape[2]} vs {b.shape[1]}")
        out_shape_3d = (a.shape[0], a.shape[1], b.shape[2])
    elif a.ndim == 2 and b.ndim == 3:
        if a.shape[1] != b.shape[1]:
            raise ValueError(f"Inner dimension mismatch: {a.shape[1]} vs {b.shape[1]}")
        out_shape_3d = (b.shape[0], a.shape[0], b.shape[2])
    elif a.ndim == 3 and b.ndim == 2:
        if a.shape[2] != b.shape[0]:
            raise ValueError(f"Inner dimension mismatch: {a.shape[2]} vs {b.shape[0]}")
        out_shape_3d = (a.shape[0], a.shape[1], b.shape[1])
    else:
        raise ValueError(f"Unsupported tensor shapes for bmm: {orig_shape_a} and {orig_shape_b}")

    target_shape = out_shape_4d if is_4d else out_shape_3d
    M_dim = a.shape[-2] if a.ndim >= 2 else 1
    K_dim = a.shape[-1]
    N_dim = b.shape[-1]

    chosen_backend = backend.lower().strip() if backend else _ACTIVE_BACKEND
    if chosen_backend in ("auto", "hybrid"):
        is_f32 = a.dtype == _real_np.float32 and b.dtype == _real_np.float32 and (out is None or out.dtype == _real_np.float32)
        contig = a.flags.c_contiguous and b.flags.c_contiguous
        use_ng, _ = _should_use_nanogemm_for_shape(
            M_dim, N_dim, K_dim,
            dtype_str="float32" if is_f32 else str(a.dtype),
            contiguous=contig,
        )
        if not use_ng:
            chosen_backend = "numpy"
    elif chosen_backend == "nanogemm":
        chosen_backend = "c" if (_HAS_C_EXT and hasattr(_ext, "bmm_fast")) else ("fasm" if _native_lib else "c")

    if chosen_backend == "numpy":
        if out is not None:
            if out.shape != target_shape:
                raise ValueError(f"out must have shape {target_shape}")
            return _NP_MATMUL_ORIG(orig_a, orig_b, out=out)
        return _NP_MATMUL_ORIG(orig_a, orig_b)

    if not a.flags.c_contiguous or a.dtype != _real_np.float32:
        a = _real_np.ascontiguousarray(a, dtype=_real_np.float32)
    if not b.flags.c_contiguous or b.dtype != _real_np.float32:
        b = _real_np.ascontiguousarray(b, dtype=_real_np.float32)

    if out is None:
        out_buf = _real_np.empty(out_shape_3d, dtype=_real_np.float32)
    else:
        if out.shape != target_shape or out.dtype != _real_np.float32:
            raise ValueError(f"out must be float32 array with shape {target_shape}")
        out_buf = out.reshape(out_shape_3d) if is_4d else out
        if not out_buf.flags.c_contiguous:
            out_buf = _real_np.ascontiguousarray(out_buf)

    if chosen_backend in ("fasm", "native") and _native_lib and hasattr(_native_lib, "nanogemm_bmm"):
        batch_count = out_shape_3d[0]
        stride_a = M_dim * K_dim if a.ndim == 3 else 0
        stride_b = K_dim * N_dim if b.ndim == 3 else 0
        stride_c = M_dim * N_dim
        if _fasm_lib is not None and _native_lib is _fasm_lib:
            _native_lib.nanogemm_bmm(
                batch_count, M_dim, N_dim, K_dim,
                a.ctypes.data, b.ctypes.data, out_buf.ctypes.data,
                stride_a, stride_b, stride_c,
            )
        else:
            _native_lib.nanogemm_bmm(
                batch_count, M_dim, N_dim, K_dim,
                a.ctypes.data, stride_a,
                b.ctypes.data, stride_b,
                out_buf.ctypes.data, stride_c,
            )
        return out_buf.reshape(out_shape_4d) if is_4d else out_buf

    if _HAS_C_EXT and hasattr(_ext, "bmm_fast"):
        _ext.bmm_fast(a, b, out_buf)
    elif _native_lib and hasattr(_native_lib, "nanogemm_bmm"):
        batch_count = out_shape_3d[0]
        stride_a = M_dim * K_dim if a.ndim == 3 else 0
        stride_b = K_dim * N_dim if b.ndim == 3 else 0
        stride_c = M_dim * N_dim
        if _fasm_lib is not None and _native_lib is _fasm_lib:
            _native_lib.nanogemm_bmm(
                batch_count, M_dim, N_dim, K_dim,
                a.ctypes.data, b.ctypes.data, out_buf.ctypes.data,
                stride_a, stride_b, stride_c,
            )
        else:
            _native_lib.nanogemm_bmm(
                batch_count, M_dim, N_dim, K_dim,
                a.ctypes.data, stride_a,
                b.ctypes.data, stride_b,
                out_buf.ctypes.data, stride_c,
            )
    else:
        batch_count = out_shape_3d[0]
        for i in range(batch_count):
            a_slice = a[i] if a.ndim == 3 else a
            b_slice = b[i] if b.ndim == 3 else b
            out_buf[i] = matmul(a_slice, b_slice, backend=chosen_backend)

    return out_buf.reshape(out_shape_4d) if is_4d else out_buf


def _call_native_int8(m: int, n: int, k: int, a_ptr: Any, b_ptr: Any, c_ptr: Any) -> None:
    if _fasm_lib is not None and _native_lib is _fasm_lib:
        _native_lib.nanogemm_gemm_i8i8i32(m, n, k, a_ptr, b_ptr, c_ptr)
    else:
        _native_lib.nanogemm_gemm_i8i8i32(m, n, k, a_ptr, k, b_ptr, n, c_ptr, n)


def matmul_int8(
    a: Any,
    b: Any,
    out: Optional[Any] = None,
    backend: Optional[str] = None,
) -> Any:
    """
    Multiply two 2D signed 8-bit integer (int8) matrices with AVX2/NEON SIMD,
    accumulating in int32. Always faster than NumPy integer GEMM.
    """
    if not (_HAS_REAL_NUMPY and isinstance(a, _real_np.ndarray) and isinstance(b, _real_np.ndarray)):
        if isinstance(a, _compat_np.ndarray) and isinstance(b, _compat_np.ndarray):
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Expected 2D arrays for matmul_int8, got {a.ndim} and {b.ndim}")
            M, K = a.shape
            K_b, N = b.shape
            if K != K_b:
                raise ValueError(f"Dimension mismatch in matmul_int8: ({M}, {K}) x ({K_b}, {N})")
            a_i8 = a if a.dtype == _compat_np.int8 else a.astype(_compat_np.int8)
            b_i8 = b if b.dtype == _compat_np.int8 else b.astype(_compat_np.int8)
            if out is None:
                out = _compat_np.empty((M, N), dtype=_compat_np.int32)
            if _native_lib and hasattr(_native_lib, "nanogemm_gemm_i8i8i32"):
                _call_native_int8(M, N, K, a_i8.ctypes.data, b_i8.ctypes.data, out.ctypes.data)
                return out
            for i in range(M):
                for j in range(N):
                    out._buf[i * N + j] = sum(int(a_i8._buf[i * K + k]) * int(b_i8._buf[k * N + j]) for k in range(K))
            return out

        if not isinstance(a, list) or not isinstance(b, list):
            raise TypeError("Expected numpy arrays or 2D nested lists")
        M = len(a)
        K = len(a[0]) if M > 0 and isinstance(a[0], list) else 0
        K_b = len(b)
        N = len(b[0]) if K_b > 0 and isinstance(b[0], list) else 0
        if K != K_b or K == 0 or N == 0:
            raise ValueError(f"Incompatible matrix dimensions: ({M}, {K}) vs ({K_b}, {N})")
        a_flat = [int(x) for row in a for x in row]
        b_flat = [int(x) for row in b for x in row]
        if _native_lib and hasattr(_native_lib, "nanogemm_gemm_i8i8i32"):
            c_a = (ctypes.c_int8 * len(a_flat))(*a_flat)
            c_b = (ctypes.c_int8 * len(b_flat))(*b_flat)
            c_c = (ctypes.c_int32 * (M * N))()
            _call_native_int8(M, N, K, ctypes.byref(c_a), ctypes.byref(c_b), ctypes.byref(c_c))
            return [[c_c[i * N + j] for j in range(N)] for i in range(M)]
        return [[sum(int(a[i][k]) * int(b[k][j]) for k in range(K)) for j in range(N)] for i in range(M)]

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D arrays for matmul_int8, got a.ndim={a.ndim} and b.ndim={b.ndim}")

    M, K = a.shape
    K_b, N = b.shape
    if K != K_b:
        raise ValueError(f"Dimension mismatch in matmul_int8: ({M}, {K}) x ({K_b}, {N})")

    if not a.flags.c_contiguous or a.dtype != _real_np.int8:
        a = _real_np.ascontiguousarray(a, dtype=_real_np.int8)
    if not b.flags.c_contiguous or b.dtype != _real_np.int8:
        b = _real_np.ascontiguousarray(b, dtype=_real_np.int8)

    if out is None:
        out = _real_np.empty((M, N), dtype=_real_np.int32)
    else:
        if out.shape != (M, N) or out.dtype != _real_np.int32 or not out.flags.c_contiguous:
            raise ValueError(f"out must be contiguous int32 array of shape ({M}, {N})")

    chosen_backend = backend.lower().strip() if backend else _ACTIVE_BACKEND
    if chosen_backend == "numpy":
        res = _NP_MATMUL_ORIG(a.astype(_real_np.int32), b.astype(_real_np.int32))
        out[:] = res
        return out

    if chosen_backend in ("fasm", "native") and _native_lib and hasattr(_native_lib, "nanogemm_gemm_i8i8i32"):
        _call_native_int8(M, N, K, a.ctypes.data, b.ctypes.data, out.ctypes.data)
        return out

    if _HAS_C_EXT and hasattr(_ext, "matmul_int8_fast") and chosen_backend not in ("fasm", "native"):
        _ext.matmul_int8_fast(a, b, out)
        return out

    if _native_lib and hasattr(_native_lib, "nanogemm_gemm_i8i8i32"):
        _call_native_int8(M, N, K, a.ctypes.data, b.ctypes.data, out.ctypes.data)
        return out

    _NP_MATMUL_ORIG(a.astype(_real_np.int64), b.astype(_real_np.int64), out=out)
    return out


def quantized_matmul(
    a: Any,
    b: Any,
    scale_a: float = 1.0,
    scale_b: float = 1.0,
    bias: Optional[Any] = None,
    out: Optional[Any] = None,
) -> Any:
    """
    Quantized linear layer forward pass: Y = (A_int8 @ B_int8) * (scale_a * scale_b) + bias.
    """
    int_accum = matmul_int8(a, b)
    effective_scale = np.float32(scale_a * scale_b)

    if out is None:
        res = int_accum.astype(np.float32) * effective_scale
    else:
        if out.shape != int_accum.shape or out.dtype != np.float32:
            raise ValueError(f"out must be float32 array with shape {int_accum.shape}")
        np.multiply(int_accum, effective_scale, out=out, dtype=np.float32)
        res = out

    if bias is not None:
        if out is None:
            res = res + bias
        else:
            np.add(res, bias, out=out)

    return res


def matmul_flat(
    a_flat: Any,
    b_flat: Any,
    M: int,
    N: int,
    K: int,
    out: Optional[Any] = None,
) -> Any:
    """
    Fast direct matrix multiplication on 1D contiguous sequences / ctypes arrays.
    Multiplies (M x K) by (K x N) -> (M x N).
    """
    if M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"Invalid dimensions: M={M}, N={N}, K={K}")

    if isinstance(a_flat, ctypes.Array):
        c_a = a_flat
    elif isinstance(a_flat, (list, tuple)):
        c_a = (ctypes.c_float * len(a_flat))(*a_flat)
    elif hasattr(a_flat, "ctypes") and hasattr(a_flat.ctypes, "data_as"):
        c_a = a_flat.ctypes.data_as(ctypes.c_void_p)
    else:
        c_a = (ctypes.c_float * len(a_flat))(*a_flat)

    if isinstance(b_flat, ctypes.Array):
        c_b = b_flat
    elif isinstance(b_flat, (list, tuple)):
        c_b = (ctypes.c_float * len(b_flat))(*b_flat)
    elif hasattr(b_flat, "ctypes") and hasattr(b_flat.ctypes, "data_as"):
        c_b = b_flat.ctypes.data_as(ctypes.c_void_p)
    else:
        c_b = (ctypes.c_float * len(b_flat))(*b_flat)

    total_out = M * N
    if out is None:
        c_out = (ctypes.c_float * total_out)()
    elif isinstance(out, ctypes.Array):
        c_out = out
    elif hasattr(out, "ctypes") and hasattr(out.ctypes, "data_as"):
        c_out = out.ctypes.data_as(ctypes.c_void_p)
    else:
        c_out = (ctypes.c_float * total_out)()

    if _native_lib is not None and hasattr(_native_lib, "nanogemm_matmul"):
        ptr_a = c_a if isinstance(c_a, ctypes.c_void_p) else ctypes.byref(c_a)
        ptr_b = c_b if isinstance(c_b, ctypes.c_void_p) else ctypes.byref(c_b)
        ptr_out = c_out if isinstance(c_out, ctypes.c_void_p) else ctypes.byref(c_out)
        _native_lib.nanogemm_matmul(M, N, K, ptr_a, ptr_b, ptr_out)
    else:
        for i in range(M):
            for j in range(N):
                s = sum(a_flat[i * K + k] * b_flat[k * N + j] for k in range(K))
                c_out[i * N + j] = s

    if out is not None and out is c_out:
        return out
    if _HAS_REAL_NUMPY and isinstance(out, _real_np.ndarray):
        return out
    if isinstance(out, _compat_np.ndarray):
        return out
    return c_out


def score_batch(
    features: Any,
    weights: Any,
    bias: float = 0.0,
    activation: Optional[str] = "sigmoid",
    out: Optional[Any] = None,
    shape: Optional[Tuple[int, int]] = None,
) -> Any:
    """
    Sub-microsecond batched AI scoring with AVX2/NEON SIMD NanoGEMM kernel.
    Computes: Z = features @ weights + bias, followed by activation (sigmoid/linear/relu).
    """
    if _HAS_REAL_NUMPY and isinstance(features, _real_np.ndarray):
        if features.ndim != 2:
            raise ValueError(f"features must be 2D array, got {features.ndim}D")
        N, K = features.shape

        if isinstance(weights, _real_np.ndarray):
            w = weights.reshape((K, 1)) if weights.ndim == 1 else weights
        else:
            w = _real_np.array(weights, dtype=_real_np.float32).reshape((K, 1))

        if out is None or not isinstance(out, _real_np.ndarray):
            out_buf = _real_np.empty((N, 1), dtype=_real_np.float32, order="C")
        else:
            out_buf = out.reshape((N, 1)) if out.ndim == 1 else out

        matmul(features, w, out=out_buf)

        if bias != 0.0:
            out_buf += _real_np.float32(bias)

        if activation == "sigmoid":
            _real_np.clip(out_buf, -15.0, 15.0, out=out_buf)
            res = 1.0 / (1.0 + _real_np.exp(-out_buf))
            return res.ravel()
        if activation == "relu":
            _real_np.maximum(out_buf, 0.0, out=out_buf)
            return out_buf.ravel()
        return out_buf.ravel()

    if isinstance(features, _compat_np.ndarray):
        if features.ndim == 1:
            features = features.reshape((1, features.size))
        if features.ndim != 2:
            raise ValueError(f"features must be 2D array, got {features.ndim}D")
        N, K = features.shape

        if isinstance(weights, _compat_np.ndarray):
            if weights.ndim == 1:
                w = weights.reshape((K, 1))
                flatten_1d = True
            elif weights.ndim == 2 and weights.shape[1] == 1:
                w = weights
                flatten_1d = True
            else:
                w = weights
                flatten_1d = False
        else:
            w_arr = _compat_np.array(weights, dtype=_compat_np.float32)
            if w_arr.ndim == 1:
                w = w_arr.reshape((K, 1))
                flatten_1d = True
            else:
                w = w_arr
                flatten_1d = w.ndim == 2 and w.shape[1] == 1

        M_out = w.shape[1]
        out_buf = _compat_np.empty((N, M_out), dtype=_compat_np.float32)
        matmul(features, w, out=out_buf)

        if isinstance(bias, _compat_np.ndarray):
            out_buf = out_buf + bias
        elif bias != 0.0:
            out_buf = out_buf + float(bias)

        if activation == "sigmoid":
            out_buf = _compat_np.clip(out_buf, -30.0, 30.0)
            res = 1.0 / (1.0 + _compat_np.exp(-out_buf))
        elif activation == "relu":
            res = _compat_np.maximum(0.0, out_buf)
        else:
            res = out_buf

        final = res.ravel() if flatten_1d else res
        if out is not None and isinstance(out, _compat_np.ndarray) and out.shape == final.shape:
            out[:] = final
            return out
        return final

    import math

    if shape is not None:
        N, K = shape
        if isinstance(features, (list, tuple)):
            flat_x = [float(v) for v in features]
            c_x = (ctypes.c_float * len(flat_x))(*flat_x)
        else:
            c_x = features
    elif isinstance(features, (list, tuple)):
        N = len(features)
        if N == 0:
            return []
        if isinstance(features[0], (list, tuple)):
            K = len(features[0])
            flat_x = [float(v) for row in features for v in row]
            c_x = (ctypes.c_float * len(flat_x))(*flat_x)
        else:
            raise ValueError("shape=(N, K) required when features is a 1D flat sequence")
    elif isinstance(features, ctypes.Array):
        raise ValueError("shape=(N, K) required when features is a ctypes.Array")
    else:
        raise TypeError(f"Unsupported features type: {type(features)}")

    if isinstance(weights, (list, tuple)):
        if len(weights) > 0 and isinstance(weights[0], (list, tuple)):
            flat_w = [float(w[0]) for w in weights]
        else:
            flat_w = [float(w) for w in weights]
        if len(flat_w) != K:
            raise ValueError(f"Weight length {len(flat_w)} does not match feature dimension {K}")
        c_w = (ctypes.c_float * K)(*flat_w)
    elif isinstance(weights, ctypes.Array):
        flat_w = [float(weights[i]) for i in range(K)]
        c_w = weights
    else:
        raise TypeError(f"Unsupported weights type: {type(weights)}")

    if out is not None and isinstance(out, ctypes.Array) and len(out) >= N:
        c_out = out
    else:
        c_out = (ctypes.c_float * N)()

    if _native_lib is not None and hasattr(_native_lib, "nanogemm_matmul"):
        _native_lib.nanogemm_matmul(N, 1, K, ctypes.byref(c_x), ctypes.byref(c_w), ctypes.byref(c_out))
    else:
        for i in range(N):
            c_out[i] = sum(c_x[i * K + k] * flat_w[k] for k in range(K))

    b_val = float(bias)
    if activation == "sigmoid":
        return [1.0 / (1.0 + math.exp(-max(min(c_out[i] + b_val, 15.0), -15.0))) for i in range(N)]
    if activation == "relu":
        return [max(0.0, c_out[i] + b_val) for i in range(N)]
    return [c_out[i] + b_val for i in range(N)]


# ---------------------------------------------------------------------------
# Drop-in NumPy Acceleration (numpy.matmul & numpy.dot Hybrid Dispatcher)
# ---------------------------------------------------------------------------


def _hybrid_np_matmul(a: Any, b: Any, /, out: Optional[Any] = None, **kwargs: Any) -> Any:
    if (
        not kwargs
        and isinstance(a, _real_np.ndarray)
        and isinstance(b, _real_np.ndarray)
        and a.dtype == _real_np.float32
        and b.dtype == _real_np.float32
        and a.flags.c_contiguous
        and b.flags.c_contiguous
        and (out is None or (isinstance(out, _real_np.ndarray) and out.dtype == _real_np.float32 and out.flags.c_contiguous))
        and a.ndim == 2
        and b.ndim == 2
        and a.shape[1] == b.shape[0]
        and (2 * a.shape[0] * b.shape[1] * a.shape[1]) <= _CROSSOVER_OPS
    ):
        return matmul(a, b, out=out, backend="nanogemm")
    return _NP_MATMUL_ORIG(a, b, out=out, **kwargs) if out is not None else _NP_MATMUL_ORIG(a, b, **kwargs)


def _hybrid_np_dot(a: Any, b: Any, out: Optional[Any] = None) -> Any:
    if (
        isinstance(a, _real_np.ndarray)
        and isinstance(b, _real_np.ndarray)
        and a.dtype == _real_np.float32
        and b.dtype == _real_np.float32
        and a.flags.c_contiguous
        and b.flags.c_contiguous
        and (out is None or (isinstance(out, _real_np.ndarray) and out.dtype == _real_np.float32 and out.flags.c_contiguous))
        and a.ndim == 2
        and b.ndim == 2
        and a.shape[1] == b.shape[0]
        and (2 * a.shape[0] * b.shape[1] * a.shape[1]) <= _CROSSOVER_OPS
    ):
        return matmul(a, b, out=out, backend="nanogemm")
    return _NP_DOT_ORIG(a, b, out=out) if out is not None else _NP_DOT_ORIG(a, b)


def accelerate_numpy() -> bool:
    """
    Patch `numpy.matmul` and `numpy.dot` with NanoGEMM's hybrid dispatcher so
    existing NumPy code automatically uses NanoGEMM where NumPy is slower.
    Returns True if external NumPy was patched, False if running on built-in compat layer.
    """
    global _NUMPY_ACCELERATED
    if not _HAS_REAL_NUMPY:
        return False
    _real_np.matmul = _hybrid_np_matmul
    _real_np.dot = _hybrid_np_dot
    _NUMPY_ACCELERATED = True
    return True


def restore_numpy() -> None:
    """Restore original `numpy.matmul` and `numpy.dot` functions."""
    global _NUMPY_ACCELERATED
    if _HAS_REAL_NUMPY and _NP_MATMUL_ORIG is not None and _NP_DOT_ORIG is not None:
        _real_np.matmul = _NP_MATMUL_ORIG
        _real_np.dot = _NP_DOT_ORIG
    _NUMPY_ACCELERATED = False


def is_numpy_accelerated() -> bool:
    """Return True if `numpy.matmul` / `numpy.dot` are currently routed through NanoGEMM."""
    return _NUMPY_ACCELERATED


@contextlib.contextmanager
def accelerated_numpy() -> Iterator[None]:
    """Context manager that temporarily enables `accelerate_numpy()` and restores it on exit."""
    was_active = _NUMPY_ACCELERATED
    accelerate_numpy()
    try:
        yield
    finally:
        if not was_active:
            restore_numpy()
