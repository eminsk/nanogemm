"""
Built-in lightweight NumPy-compatible array & math layer for NanoGEMM.

Used automatically as `nanogemm.np` / `nanogemm.numpy` when external `numpy`
is unavailable (for example on PyPy 3.12 or early CPython 3.16 alpha builds),
while keeping zero-copy ctypes buffers compatible with NanoGEMM's SIMD kernels.
"""

from __future__ import annotations

import builtins
import ctypes
import math
import random as _py_random
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

__version__ = "2.5.5-nanogemm-compat"
__is_nanogemm_compat__ = True


class _DType:
    def __init__(self, name: str, ctype: Any, py_cast: Any, is_float: bool) -> None:
        self.name = name
        self.ctype = ctype
        self.py_cast = py_cast
        self.is_float = is_float
        self.itemsize = ctypes.sizeof(ctype)

    def __call__(self, value: Any) -> Any:
        return self.py_cast(value)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _DType):
            return self.name == other.name
        if isinstance(other, str):
            return self.name == other
        return False

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return f"dtype('{self.name}')"

    def __str__(self) -> str:
        return self.name


float32 = _DType("float32", ctypes.c_float, float, True)
float64 = _DType("float64", ctypes.c_double, float, True)
int8 = _DType("int8", ctypes.c_int8, int, False)
int32 = _DType("int32", ctypes.c_int32, int, False)
int64 = _DType("int64", ctypes.c_int64, int, False)
bool_ = _DType("bool", ctypes.c_bool, bool, False)

_DTYPE_MAP = {
    "float32": float32,
    "f4": float32,
    "f": float32,
    float: float64,
    "float64": float64,
    "f8": float64,
    "d": float64,
    "int8": int8,
    "i1": int8,
    "b": int8,
    "int32": int32,
    "i4": int32,
    "i": int32,
    int: int64,
    "int64": int64,
    "i8": int64,
    "bool": bool_,
    bool: bool_,
}


def _resolve_dtype(dtype: Any, default: _DType = float32) -> _DType:
    if dtype is None:
        return default
    if isinstance(dtype, _DType):
        return dtype
    if dtype in _DTYPE_MAP:
        return _DTYPE_MAP[dtype]
    key = str(dtype).replace("<class '", "").replace("'>", "").lower()
    if key in _DTYPE_MAP:
        return _DTYPE_MAP[key]
    raise TypeError(f"Unsupported dtype: {dtype!r}")


def _infer_shape_and_flat(obj: Any) -> Tuple[Tuple[int, ...], List[Any]]:
    if isinstance(obj, ndarray):
        return obj.shape, obj.ravel().tolist()
    if not isinstance(obj, (list, tuple)):
        return (), [obj]
    if len(obj) == 0:
        return (0,), []
    first = obj[0]
    if isinstance(first, (list, tuple)):
        sub_shapes = []
        flat: List[Any] = []
        for item in obj:
            s, f = _infer_shape_and_flat(item)
            sub_shapes.append(s)
            flat.extend(f)
        if len(set(sub_shapes)) != 1:
            raise ValueError("Inhomogeneous nested sequence")
        return (len(obj),) + sub_shapes[0], flat
    return (len(obj),), list(obj)


def _prod(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


class _Flags:
    c_contiguous = True
    f_contiguous = False
    writeable = True


class _CtypesAccessor:
    def __init__(self, buf: Any) -> None:
        self._buf = buf
        self.data = ctypes.addressof(buf) if len(buf) > 0 else 0

    def data_as(self, ptr_type: Any) -> Any:
        return ctypes.cast(self._buf, ptr_type)


class ndarray:
    """Zero-copy ctypes-backed N-dimensional array compatible with NanoGEMM."""

    __slots__ = ("shape", "ndim", "size", "dtype", "_buf", "flags", "ctypes")

    def __init__(
        self,
        shape: Union[int, Tuple[int, ...]],
        dtype: Any = float32,
        buffer: Optional[Any] = None,
    ) -> None:
        if isinstance(shape, int):
            shape = (shape,)
        self.shape: Tuple[int, ...] = tuple(int(s) for s in shape)
        self.ndim: int = len(self.shape)
        self.size: int = _prod(self.shape)
        self.dtype: _DType = _resolve_dtype(dtype)
        if buffer is not None:
            self._buf = buffer
        else:
            self._buf = (self.dtype.ctype * (self.size if self.size > 0 else 0))()
        self.flags = _Flags()
        self.ctypes = _CtypesAccessor(self._buf)

    def _flat_index(self, idx: Union[int, Tuple[int, ...]]) -> int:
        if isinstance(idx, int):
            if self.ndim != 1:
                raise IndexError("Use tuple indexing for multidimensional access")
            if idx < 0:
                idx += self.shape[0]
            return idx
        if len(idx) != self.ndim:
            raise IndexError(f"Expected {self.ndim} indices, got {len(idx)}")
        flat = 0
        stride = 1
        for dim, pos in zip(reversed(self.shape), reversed(idx)):
            if pos < 0:
                pos += dim
            if pos < 0 or pos >= dim:
                raise IndexError(f"Index {pos} out of bounds for axis with size {dim}")
            flat += pos * stride
            stride *= dim
        return flat

    def __len__(self) -> int:
        return self.shape[0] if self.ndim > 0 else 0

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple):
            if all(isinstance(k, int) for k in key) and len(key) == self.ndim:
                return self._buf[self._flat_index(key)]
            if self.ndim == 2 and all(isinstance(k, slice) for k in key):
                r_idx = range(*key[0].indices(self.shape[0]))
                c_idx = range(*key[1].indices(self.shape[1]))
                rows = [[self._buf[r * self.shape[1] + c] for c in c_idx] for r in r_idx]
                return array(rows, dtype=self.dtype)
            if len(key) < self.ndim and all(isinstance(k, int) for k in key):
                sub_shape = self.shape[len(key):]
                sub_size = _prod(sub_shape)
                offset = 0
                stride = self.size
                for dim, pos in zip(self.shape, key):
                    stride //= dim
                    if pos < 0:
                        pos += dim
                    offset += pos * stride
                out = ndarray(sub_shape, dtype=self.dtype)
                for i in range(sub_size):
                    out._buf[i] = self._buf[offset + i]
                return out
            raise IndexError(f"Unsupported slice/index: {key!r}")
        if isinstance(key, int):
            if key < 0:
                key += self.shape[0]
            if self.ndim == 1:
                return self._buf[key]
            sub_shape = self.shape[1:]
            sub_size = _prod(sub_shape)
            offset = key * sub_size
            out = ndarray(sub_shape, dtype=self.dtype)
            for i in range(sub_size):
                out._buf[i] = self._buf[offset + i]
            return out
        if isinstance(key, slice):
            indices = range(*key.indices(self.shape[0]))
            if self.ndim == 1:
                return array([self._buf[i] for i in indices], dtype=self.dtype)
            return array([self[i].tolist() for i in indices], dtype=self.dtype)
        raise IndexError(f"Unsupported index: {key!r}")

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, slice) and key == slice(None):
            if isinstance(value, ndarray):
                for i in range(min(self.size, value.size)):
                    self._buf[i] = self.dtype.py_cast(value._buf[i])
            elif isinstance(value, (int, float)):
                v = self.dtype.py_cast(value)
                for i in range(self.size):
                    self._buf[i] = v
            else:
                flat = _infer_shape_and_flat(value)[1]
                for i in range(min(self.size, len(flat))):
                    self._buf[i] = self.dtype.py_cast(flat[i])
            return
        if isinstance(key, tuple) and all(isinstance(k, int) for k in key) and len(key) == self.ndim:
            self._buf[self._flat_index(key)] = self.dtype.py_cast(value)
            return
        if isinstance(key, int):
            if self.ndim == 1:
                if key < 0:
                    key += self.shape[0]
                self._buf[key] = self.dtype.py_cast(value)
                return
            sub_shape = self.shape[1:]
            sub_size = _prod(sub_shape)
            if key < 0:
                key += self.shape[0]
            offset = key * sub_size
            flat = value._buf if isinstance(value, ndarray) else _infer_shape_and_flat(value)[1]
            for i in range(sub_size):
                self._buf[offset + i] = self.dtype.py_cast(flat[i])
            return
        raise IndexError(f"Unsupported assignment index: {key!r}")

    def reshape(self, *shape: Any) -> "ndarray":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            new_shape = tuple(int(s) for s in shape[0])
        else:
            new_shape = tuple(int(s) for s in shape)
        neg_idx = [i for i, s in enumerate(new_shape) if s == -1]
        if len(neg_idx) == 1:
            known = _prod([s for s in new_shape if s != -1])
            inferred = self.size // known
            lst = list(new_shape)
            lst[neg_idx[0]] = inferred
            new_shape = tuple(lst)
        if _prod(new_shape) != self.size:
            raise ValueError(f"Cannot reshape array of size {self.size} into shape {new_shape}")
        return ndarray(new_shape, dtype=self.dtype, buffer=self._buf)

    def ravel(self) -> "ndarray":
        return self.reshape((self.size,))

    def flatten(self) -> "ndarray":
        return self.copy().ravel()

    def copy(self) -> "ndarray":
        out = ndarray(self.shape, dtype=self.dtype)
        ctypes.memmove(out._buf, self._buf, self.size * self.dtype.itemsize)
        return out

    def astype(self, dtype: Any) -> "ndarray":
        dt = _resolve_dtype(dtype)
        if dt == self.dtype:
            return self.copy()
        out = ndarray(self.shape, dtype=dt)
        cast_fn = dt.py_cast
        src = self._buf
        dst = out._buf
        for i in range(self.size):
            dst[i] = cast_fn(src[i])
        return out

    def tolist(self) -> Any:
        if self.ndim == 0:
            return self._buf[0]
        if self.ndim == 1:
            return [self._buf[i] for i in range(self.size)]

        def _build(offset: int, dims: Tuple[int, ...]) -> List[Any]:
            if len(dims) == 1:
                return [self._buf[offset + i] for i in range(dims[0])]
            step = _prod(dims[1:])
            return [_build(offset + i * step, dims[1:]) for i in range(dims[0])]

        return _build(0, self.shape)

    @property
    def T(self) -> "ndarray":
        if self.ndim != 2:
            raise ValueError("T property in compat layer supports 2D matrices")
        M, N = self.shape
        out = ndarray((N, M), dtype=self.dtype)
        for i in range(M):
            for j in range(N):
                out._buf[j * M + i] = self._buf[i * N + j]
        return out

    def _binary_op(self, other: Any, op: Any, result_dtype: Optional[_DType] = None) -> "ndarray":
        dt = result_dtype or self.dtype
        out = ndarray(self.shape, dtype=dt)
        if isinstance(other, ndarray):
            if other.shape == self.shape:
                for i in range(self.size):
                    out._buf[i] = dt.py_cast(op(self._buf[i], other._buf[i]))
                return out
            if self.ndim == 2 and other.ndim == 1 and other.shape[0] == self.shape[1]:
                rows, cols = self.shape
                for i in range(rows):
                    row_off = i * cols
                    for j in range(cols):
                        out._buf[row_off + j] = dt.py_cast(op(self._buf[row_off + j], other._buf[j]))
                return out
            if other.size == 1:
                val = other._buf[0]
                for i in range(self.size):
                    out._buf[i] = dt.py_cast(op(self._buf[i], val))
                return out
            raise ValueError(f"Operands could not be broadcast together with shapes {self.shape} {other.shape}")
        val = other
        for i in range(self.size):
            out._buf[i] = dt.py_cast(op(self._buf[i], val))
        return out

    def __add__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> "ndarray":
        return self.__add__(other)

    def __iadd__(self, other: Any) -> "ndarray":
        res = self.__add__(other)
        ctypes.memmove(self._buf, res._buf, self.size * self.dtype.itemsize)
        return self

    def __sub__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: b - a)

    def __mul__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> "ndarray":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "ndarray":
        dt = float32 if self.dtype == float32 else float64
        return self._binary_op(other, lambda a, b: a / b, result_dtype=dt)

    def __rtruediv__(self, other: Any) -> "ndarray":
        dt = float32 if self.dtype == float32 else float64
        return self._binary_op(other, lambda a, b: b / a, result_dtype=dt)

    def __neg__(self) -> "ndarray":
        out = ndarray(self.shape, dtype=self.dtype)
        for i in range(self.size):
            out._buf[i] = -self._buf[i]
        return out

    def __matmul__(self, other: Any) -> "ndarray":
        return matmul(self, other)

    def __repr__(self) -> str:
        return f"array({self.tolist()!r}, dtype={self.dtype.name})"


def array(obj: Any, dtype: Any = None) -> ndarray:
    if isinstance(obj, ndarray):
        return obj.astype(dtype) if dtype is not None else obj.copy()
    shape, flat = _infer_shape_and_flat(obj)
    if dtype is None:
        has_float = any(isinstance(x, float) for x in flat)
        dt = float32 if has_float else int64
    else:
        dt = _resolve_dtype(dtype)
    out = ndarray(shape, dtype=dt)
    cast_fn = dt.py_cast
    for i, val in enumerate(flat):
        out._buf[i] = cast_fn(val)
    return out


def asarray(obj: Any, dtype: Any = None) -> ndarray:
    if isinstance(obj, ndarray) and (dtype is None or _resolve_dtype(dtype) == obj.dtype):
        return obj
    return array(obj, dtype=dtype)


def ascontiguousarray(obj: Any, dtype: Any = None) -> ndarray:
    return asarray(obj, dtype=dtype)


def empty(shape: Union[int, Tuple[int, ...]], dtype: Any = float32, order: str = "C") -> ndarray:
    return ndarray(shape, dtype=dtype)


def zeros(shape: Union[int, Tuple[int, ...]], dtype: Any = float32) -> ndarray:
    return ndarray(shape, dtype=dtype)


def ones(shape: Union[int, Tuple[int, ...]], dtype: Any = float32) -> ndarray:
    out = ndarray(shape, dtype=dtype)
    val = out.dtype.py_cast(1)
    for i in range(out.size):
        out._buf[i] = val
    return out


def full(shape: Union[int, Tuple[int, ...]], fill_value: Any, dtype: Any = None) -> ndarray:
    dt = _resolve_dtype(dtype, float32 if isinstance(fill_value, float) else int64)
    out = ndarray(shape, dtype=dt)
    val = dt.py_cast(fill_value)
    for i in range(out.size):
        out._buf[i] = val
    return out


def arange(start: int, stop: Optional[int] = None, step: int = 1, dtype: Any = None) -> ndarray:
    if stop is None:
        vals = list(range(start))
    else:
        vals = list(range(start, stop, step))
    return array(vals, dtype=dtype or int64)


def eye(n: int, m: Optional[int] = None, dtype: Any = float32) -> ndarray:
    cols = n if m is None else m
    out = zeros((n, cols), dtype=dtype)
    one = out.dtype.py_cast(1)
    for i in range(min(n, cols)):
        out._buf[i * cols + i] = one
    return out


def multiply(x1: Any, x2: Any, out: Optional[ndarray] = None, dtype: Any = None) -> ndarray:
    a = asarray(x1)
    res = a * x2
    if dtype is not None:
        res = res.astype(dtype)
    if out is not None:
        out[:] = res
        return out
    return res


def add(x1: Any, x2: Any, out: Optional[ndarray] = None) -> ndarray:
    a = asarray(x1)
    res = a + x2
    if out is not None:
        out[:] = res
        return out
    return res


def maximum(x1: Any, x2: Any, out: Optional[ndarray] = None) -> ndarray:
    a = asarray(x1)
    b_val = x2 if isinstance(x2, (int, float)) else None
    res = ndarray(a.shape, dtype=a.dtype)
    if b_val is not None:
        for i in range(a.size):
            res._buf[i] = a._buf[i] if a._buf[i] >= b_val else a.dtype.py_cast(b_val)
    else:
        b = asarray(x2, dtype=a.dtype)
        for i in range(a.size):
            res._buf[i] = a._buf[i] if a._buf[i] >= b._buf[i] else b._buf[i]
    if out is not None:
        out[:] = res
        return out
    return res


def clip(a: Any, a_min: float, a_max: float, out: Optional[ndarray] = None) -> ndarray:
    arr = asarray(a)
    res = ndarray(arr.shape, dtype=arr.dtype)
    for i in range(arr.size):
        v = arr._buf[i]
        if v < a_min:
            v = arr.dtype.py_cast(a_min)
        elif v > a_max:
            v = arr.dtype.py_cast(a_max)
        res._buf[i] = v
    if out is not None:
        out[:] = res
        return out
    return res


def exp(x: Any) -> ndarray:
    arr = asarray(x)
    res = ndarray(arr.shape, dtype=float32 if arr.dtype == float32 else float64)
    for i in range(arr.size):
        res._buf[i] = math.exp(arr._buf[i])
    return res


def abs(x: Any) -> ndarray:  # noqa: A001
    arr = asarray(x)
    res = ndarray(arr.shape, dtype=arr.dtype)
    for i in range(arr.size):
        v = arr._buf[i]
        res._buf[i] = -v if v < 0 else v
    return res


def max(x: Any) -> Any:  # noqa: A001
    arr = asarray(x)
    if arr.size == 0:
        raise ValueError("zero-size array to reduction operation maximum which has no identity")
    m = arr._buf[0]
    for i in range(1, arr.size):
        if arr._buf[i] > m:
            m = arr._buf[i]
    return m


def allclose(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    aa = asarray(a)
    bb = asarray(b)
    if aa.shape != bb.shape:
        return False
    for i in range(aa.size):
        va = float(aa._buf[i])
        vb = float(bb._buf[i])
        if math.isnan(va) or math.isnan(vb):
            return False
        if not (math.fabs(va - vb) <= (atol + rtol * math.fabs(vb))):
            return False
    return True


def array_equal(a: Any, b: Any) -> bool:
    aa = asarray(a)
    bb = asarray(b)
    if aa.shape != bb.shape:
        return False
    for i in range(aa.size):
        if aa._buf[i] != bb._buf[i]:
            return False
    return True


def trace(a: Any) -> float:
    arr = asarray(a)
    if arr.ndim != 2:
        raise ValueError("trace requires 2D array")
    n = min(arr.shape[0], arr.shape[1])
    return sum(float(arr._buf[i * arr.shape[1] + i]) for i in range(n))


class _Linalg:
    @staticmethod
    def norm(x: Any) -> float:
        arr = asarray(x)
        return math.sqrt(sum(float(arr._buf[i]) ** 2 for i in range(arr.size)))


linalg = _Linalg()


def matmul(a: Any, b: Any, out: Optional[ndarray] = None) -> ndarray:
    import nanogemm.core as _core

    aa = asarray(a)
    bb = asarray(b)
    if aa.dtype == int8 and bb.dtype == int8:
        res = _core.matmul_int8(aa, bb)
        if out is not None:
            out[:] = res
            return out
        return res
    return _core.matmul(aa, bb, out=out)


def dot(a: Any, b: Any, out: Optional[ndarray] = None) -> Any:
    aa = asarray(a)
    bb = asarray(b)
    if aa.ndim == 1 and bb.ndim == 1:
        if aa.size != bb.size:
            raise ValueError(f"Dot size mismatch: {aa.size} vs {bb.size}")
        return sum(aa._buf[i] * bb._buf[i] for i in range(aa.size))
    return matmul(aa, bb, out=out)


class _Generator:
    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = _py_random.Random(seed)

    def standard_normal(self, size: Union[int, Tuple[int, ...]]) -> ndarray:
        shape = (size,) if isinstance(size, int) else tuple(size)
        out = ndarray(shape, dtype=float64)
        for i in range(out.size):
            out._buf[i] = self._rng.gauss(0.0, 1.0)
        return out

    def integers(self, low: int, high: Optional[int] = None, size: Union[int, Tuple[int, ...]] = 1, dtype: Any = int64) -> ndarray:
        if high is None:
            low, high = 0, low
        shape = (size,) if isinstance(size, int) else tuple(size)
        out = ndarray(shape, dtype=dtype)
        for i in range(out.size):
            out._buf[i] = self._rng.randrange(low, high)
        return out


class _RandomModule:
    def __init__(self) -> None:
        self._rng = _py_random.Random()

    def seed(self, s: Optional[int] = None) -> None:
        self._rng.seed(s)

    def default_rng(self, seed: Optional[int] = None) -> _Generator:
        return _Generator(seed)

    def randn(self, *dims: int) -> ndarray:
        shape = dims if dims else (1,)
        out = ndarray(shape, dtype=float64)
        for i in range(out.size):
            out._buf[i] = self._rng.gauss(0.0, 1.0)
        return out

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Union[int, Tuple[int, ...]] = 1) -> ndarray:
        shape = (size,) if isinstance(size, int) else tuple(size)
        out = ndarray(shape, dtype=float64)
        for i in range(out.size):
            out._buf[i] = self._rng.uniform(low, high)
        return out

    def randint(self, low: int, high: Optional[int] = None, size: Union[int, Tuple[int, ...]] = 1, dtype: Any = int64) -> ndarray:
        if high is None:
            low, high = 0, low
        shape = (size,) if isinstance(size, int) else tuple(size)
        out = ndarray(shape, dtype=dtype)
        for i in range(out.size):
            out._buf[i] = self._rng.randrange(low, high)
        return out


random = _RandomModule()
