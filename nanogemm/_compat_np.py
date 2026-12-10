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
from typing import Any, List, Optional, Sequence, Tuple, Union

__version__ = "2.5.5-nanogemm-compat"
__is_nanogemm_compat__ = True

nan = float("nan")
inf = float("inf")
pi = math.pi
e = math.e


class floating(float):
    """Compat base class matching numpy.floating for isinstance checks."""


class integer(int):
    """Compat base class matching numpy.integer for isinstance checks."""


class bool_(int):
    """Compat boolean scalar class matching numpy.bool_."""

    def __new__(cls, val: Any = False) -> "bool_":
        return super().__new__(cls, 1 if val else 0)

    def __repr__(self) -> str:
        return "True" if self else "False"


class _DType:
    def __init__(self, name: str, ctype: Any, py_cast: Any, is_float: bool) -> None:
        self.name = name
        self.ctype = ctype
        self.py_cast = py_cast
        self.is_float = is_float
        self.itemsize = ctypes.sizeof(ctype)

    def __call__(self, value: Any = 0) -> Any:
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
_bool_dtype = _DType("bool", ctypes.c_bool, bool, False)
bool = builtins.bool  # noqa: A001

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
    "bool": _bool_dtype,
    builtins.bool: _bool_dtype,
    bool_: _bool_dtype,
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
        if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes)):
            seq = list(obj)
            return _infer_shape_and_flat(seq)
        return (), [obj]
    if len(obj) == 0:
        return (0,), []
    first = obj[0]
    if isinstance(first, (list, tuple, ndarray)):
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
            if idx < 0 or idx >= self.shape[0]:
                raise IndexError(f"Index {idx} out of bounds for axis with size {self.shape[0]}")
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

    def __iter__(self):
        if self.ndim == 0:
            raise TypeError("iteration over a 0-d array")
        for i in range(self.shape[0]):
            yield self[i]

    def __float__(self) -> float:
        if self.size == 1:
            return float(self._buf[0])
        raise TypeError("only length-1 arrays can be converted to Python scalars")

    def __int__(self) -> int:
        if self.size == 1:
            return int(self._buf[0])
        raise TypeError("only length-1 arrays can be converted to Python scalars")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, ndarray) and key.dtype == _bool_dtype:
            vals = [self._buf[i] for i in range(builtins.min(self.size, key.size)) if key._buf[i]]
            return array(vals, dtype=self.dtype)
        if isinstance(key, tuple):
            if all(isinstance(k, int) for k in key) and len(key) == self.ndim:
                return self._buf[self._flat_index(key)]
            if self.ndim == 2:
                r_key, c_key = key
                if isinstance(r_key, slice) and isinstance(c_key, int):
                    if c_key < 0:
                        c_key += self.shape[1]
                    r_idx = range(*r_key.indices(self.shape[0]))
                    return array([self._buf[r * self.shape[1] + c_key] for r in r_idx], dtype=self.dtype)
                if isinstance(r_key, int) and isinstance(c_key, slice):
                    if r_key < 0:
                        r_key += self.shape[0]
                    c_idx = range(*c_key.indices(self.shape[1]))
                    return array([self._buf[r_key * self.shape[1] + c] for c in c_idx], dtype=self.dtype)
                if isinstance(r_key, slice) and isinstance(c_key, slice):
                    r_idx = range(*r_key.indices(self.shape[0]))
                    c_idx = range(*c_key.indices(self.shape[1]))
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
            if key < 0 or key >= self.shape[0]:
                raise IndexError(f"Index {key} out of bounds")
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
        if isinstance(key, ndarray) and key.dtype == _bool_dtype:
            if isinstance(value, ndarray):
                vi = 0
                for i in range(builtins.min(self.size, key.size)):
                    if key._buf[i]:
                        self._buf[i] = self.dtype.py_cast(value._buf[vi])
                        vi += 1
            elif hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
                it = iter(value)
                for i in range(builtins.min(self.size, key.size)):
                    if key._buf[i]:
                        self._buf[i] = self.dtype.py_cast(next(it))
            else:
                v = self.dtype.py_cast(value)
                for i in range(builtins.min(self.size, key.size)):
                    if key._buf[i]:
                        self._buf[i] = v
            return
        if isinstance(key, slice):
            if self.ndim == 1:
                indices = list(range(*key.indices(self.shape[0])))
                if isinstance(value, ndarray):
                    for idx, src_i in zip(indices, range(value.size)):
                        self._buf[idx] = self.dtype.py_cast(value._buf[src_i])
                elif hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
                    for idx, val in zip(indices, value):
                        self._buf[idx] = self.dtype.py_cast(val)
                else:
                    v = self.dtype.py_cast(value)
                    for idx in indices:
                        self._buf[idx] = v
                return
            if key == slice(None):
                if isinstance(value, ndarray):
                    for i in range(builtins.min(self.size, value.size)):
                        self._buf[i] = self.dtype.py_cast(value._buf[i])
                elif isinstance(value, (int, float)):
                    v = self.dtype.py_cast(value)
                    for i in range(self.size):
                        self._buf[i] = v
                else:
                    flat = _infer_shape_and_flat(value)[1]
                    for i in range(builtins.min(self.size, len(flat))):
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

    def unique(self) -> "ndarray":
        seen = list(dict.fromkeys(self._buf[i] for i in range(self.size)))
        return array(seen, dtype=self.dtype)

    def all(self, axis: Optional[int] = None) -> Any:
        return all(self, axis=axis)

    def any(self, axis: Optional[int] = None) -> Any:
        return any(self, axis=axis)

    def sum(self, axis: Optional[int] = None) -> Any:
        return sum(self, axis=axis)

    def mean(self, axis: Optional[int] = None) -> Any:
        return mean(self, axis=axis)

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
            if self.ndim == 2 and other.ndim == 2 and other.shape == (self.shape[0], 1):
                rows, cols = self.shape
                for i in range(rows):
                    row_off = i * cols
                    v = other._buf[i]
                    for j in range(cols):
                        out._buf[row_off + j] = dt.py_cast(op(self._buf[row_off + j], v))
                return out
            if self.ndim == 2 and other.ndim == 2 and other.shape == (1, self.shape[1]):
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
        return self._binary_op(other, lambda a, b: a / b if b != 0 else (math.copysign(inf, a) if a != 0 else nan), result_dtype=dt)

    def __rtruediv__(self, other: Any) -> "ndarray":
        dt = float32 if self.dtype == float32 else float64
        return self._binary_op(other, lambda a, b: b / a if a != 0 else (math.copysign(inf, b) if b != 0 else nan), result_dtype=dt)

    def __neg__(self) -> "ndarray":
        out = ndarray(self.shape, dtype=self.dtype)
        for i in range(self.size):
            out._buf[i] = -self._buf[i]
        return out

    def __abs__(self) -> "ndarray":
        return abs(self)

    def __gt__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: a > b, result_dtype=_bool_dtype)

    def __lt__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: a < b, result_dtype=_bool_dtype)

    def __ge__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: a >= b, result_dtype=_bool_dtype)

    def __le__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: a <= b, result_dtype=_bool_dtype)

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        return self._binary_op(other, lambda a, b: a == b, result_dtype=_bool_dtype)

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        return self._binary_op(other, lambda a, b: a != b, result_dtype=_bool_dtype)

    def __and__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: builtins.bool(a) and builtins.bool(b), result_dtype=_bool_dtype)

    def __or__(self, other: Any) -> "ndarray":
        return self._binary_op(other, lambda a, b: builtins.bool(a) or builtins.bool(b), result_dtype=_bool_dtype)

    def __invert__(self) -> "ndarray":
        out = ndarray(self.shape, dtype=_bool_dtype)
        for i in range(self.size):
            out._buf[i] = not builtins.bool(self._buf[i])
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
        has_bool = builtins.all(isinstance(x, builtins.bool) for x in flat) and len(flat) > 0
        has_float = builtins.any(isinstance(x, float) for x in flat)
        dt = _bool_dtype if has_bool else (float32 if has_float else int64)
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
    vals = list(range(start)) if stop is None else list(range(start, stop, step))
    return array(vals, dtype=dtype or int64)


def linspace(start: float, stop: float, num: int = 50, dtype: Any = float64) -> ndarray:
    if num <= 0:
        return ndarray((0,), dtype=dtype)
    if num == 1:
        return array([float(start)], dtype=dtype)
    step = (stop - start) / (num - 1)
    return array([start + i * step for i in range(num)], dtype=dtype)


def eye(n: int, m: Optional[int] = None, dtype: Any = float32) -> ndarray:
    cols = n if m is None else m
    out = zeros((n, cols), dtype=dtype)
    one = out.dtype.py_cast(1)
    for i in range(builtins.min(n, cols)):
        out._buf[i * cols + i] = one
    return out


def tile(a: Any, reps: Union[int, Tuple[int, ...]]) -> ndarray:
    arr = asarray(a)
    if isinstance(reps, int):
        reps = (reps,)
    if arr.ndim == 1 and len(reps) == 2:
        r0, r1 = reps
        row = arr.tolist() * r1
        return array([row[:] for _ in range(r0)], dtype=arr.dtype)
    if arr.ndim == 1 and len(reps) == 1:
        return array(arr.tolist() * reps[0], dtype=arr.dtype)
    if arr.ndim == 2 and len(reps) == 2:
        rows = [r * reps[1] for r in arr.tolist()]
        return array(rows * reps[0], dtype=arr.dtype)
    raise ValueError(f"Unsupported tile shape {arr.shape} with reps {reps}")


def isscalar(x: Any) -> builtins.bool:
    return isinstance(x, (int, float, builtins.bool, complex, str, bytes, floating, integer, bool_))


def shares_memory(a: Any, b: Any) -> builtins.bool:
    return isinstance(a, ndarray) and isinstance(b, ndarray) and a._buf is b._buf


def copyto(dst: ndarray, src: Any) -> None:
    s = asarray(src, dtype=dst.dtype)
    for i in range(builtins.min(dst.size, s.size)):
        dst._buf[i] = dst.dtype.py_cast(s._buf[i])


def isfinite(x: Any) -> Any:
    if isscalar(x):
        if isinstance(x, builtins.bool):
            return True
        return math.isfinite(float(x))
    arr = asarray(x)
    out = ndarray(arr.shape, dtype=_bool_dtype)
    for i in range(arr.size):
        out._buf[i] = math.isfinite(float(arr._buf[i]))
    return out


def isnan(x: Any) -> Any:
    if isscalar(x):
        if isinstance(x, builtins.bool):
            return False
        return math.isnan(float(x))
    arr = asarray(x)
    out = ndarray(arr.shape, dtype=_bool_dtype)
    for i in range(arr.size):
        out._buf[i] = math.isnan(float(arr._buf[i]))
    return out


def isinf(x: Any) -> Any:
    if isscalar(x):
        if isinstance(x, builtins.bool):
            return False
        return math.isinf(float(x))
    arr = asarray(x)
    out = ndarray(arr.shape, dtype=_bool_dtype)
    for i in range(arr.size):
        out._buf[i] = math.isinf(float(arr._buf[i]))
    return out


def where(cond: Any, x: Any = None, y: Any = None) -> Any:
    c = asarray(cond)
    if x is None and y is None:
        return (array([i for i in range(c.size) if builtins.bool(c._buf[i])], dtype=int64),)
    x_scalar = isscalar(x)
    y_scalar = isscalar(y)
    x_arr = None if x_scalar else asarray(x)
    y_arr = None if y_scalar else asarray(y)
    dt = float64 if (isinstance(x, float) or isinstance(y, float) or (x_arr and x_arr.dtype.is_float) or (y_arr and y_arr.dtype.is_float)) else (x_arr.dtype if x_arr else float64)
    out = ndarray(c.shape, dtype=dt)
    for i in range(c.size):
        vx = x if x_scalar else x_arr._buf[i]  # type: ignore[union-attr]
        vy = y if y_scalar else y_arr._buf[i]  # type: ignore[union-attr]
        out._buf[i] = dt.py_cast(vx if builtins.bool(c._buf[i]) else vy)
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


def maximum(x1: Any, x2: Any, out: Optional[ndarray] = None) -> Any:
    if isscalar(x1) and isscalar(x2):
        return builtins.max(x1, x2)
    if isscalar(x1) and not isscalar(x2):
        x1, x2 = x2, x1
    a = asarray(x1)
    b_val = x2 if isscalar(x2) else None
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


def minimum(x1: Any, x2: Any, out: Optional[ndarray] = None) -> Any:
    if isscalar(x1) and isscalar(x2):
        return builtins.min(x1, x2)
    if isscalar(x1) and not isscalar(x2):
        x1, x2 = x2, x1
    a = asarray(x1)
    b_val = x2 if isscalar(x2) else None
    res = ndarray(a.shape, dtype=a.dtype)
    if b_val is not None:
        for i in range(a.size):
            res._buf[i] = a._buf[i] if a._buf[i] <= b_val else a.dtype.py_cast(b_val)
    else:
        b = asarray(x2, dtype=a.dtype)
        for i in range(a.size):
            res._buf[i] = a._buf[i] if a._buf[i] <= b._buf[i] else b._buf[i]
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


def exp(x: Any) -> Any:
    if isscalar(x):
        return math.exp(float(x))
    arr = asarray(x)
    dt = float32 if arr.dtype == float32 else float64
    res = ndarray(arr.shape, dtype=dt)
    for i in range(arr.size):
        res._buf[i] = math.exp(arr._buf[i])
    return res


def sin(x: Any) -> Any:
    if isscalar(x):
        return math.sin(float(x))
    arr = asarray(x)
    res = ndarray(arr.shape, dtype=float64)
    for i in range(arr.size):
        res._buf[i] = math.sin(arr._buf[i])
    return res


def cos(x: Any) -> Any:
    if isscalar(x):
        return math.cos(float(x))
    arr = asarray(x)
    res = ndarray(arr.shape, dtype=float64)
    for i in range(arr.size):
        res._buf[i] = math.cos(arr._buf[i])
    return res


def sqrt(x: Any) -> Any:
    if isscalar(x):
        return math.sqrt(float(x))
    arr = asarray(x)
    res = ndarray(arr.shape, dtype=float64)
    for i in range(arr.size):
        res._buf[i] = math.sqrt(arr._buf[i])
    return res


def abs(x: Any) -> Any:  # noqa: A001
    if isscalar(x):
        return builtins.abs(x)
    arr = asarray(x)
    res = ndarray(arr.shape, dtype=arr.dtype)
    for i in range(arr.size):
        v = arr._buf[i]
        res._buf[i] = -v if v < 0 else v
    return res


def max(x: Any, axis: Optional[int] = None) -> Any:  # noqa: A001
    arr = asarray(x)
    if arr.size == 0:
        raise ValueError("zero-size array to reduction operation maximum which has no identity")
    if axis is None:
        return builtins.max(arr._buf[i] for i in range(arr.size))
    raise NotImplementedError("axis max in compat layer")


def min(x: Any, axis: Optional[int] = None) -> Any:  # noqa: A001
    arr = asarray(x)
    if arr.size == 0:
        raise ValueError("zero-size array to reduction operation minimum which has no identity")
    if axis is None:
        return builtins.min(arr._buf[i] for i in range(arr.size))
    raise NotImplementedError("axis min in compat layer")


def sum(x: Any, axis: Optional[int] = None) -> Any:  # noqa: A001
    arr = asarray(x)
    if axis is None:
        return builtins.sum(arr._buf[i] for i in range(arr.size))
    if axis == 1 and arr.ndim == 2:
        rows, cols = arr.shape
        return array([builtins.sum(arr._buf[r * cols + c] for c in range(cols)) for r in range(rows)], dtype=arr.dtype)
    if axis == 0 and arr.ndim == 2:
        rows, cols = arr.shape
        return array([builtins.sum(arr._buf[r * cols + c] for r in range(rows)) for c in range(cols)], dtype=arr.dtype)
    raise NotImplementedError("unsupported axis for sum")


def mean(x: Any, axis: Optional[int] = None) -> Any:
    arr = asarray(x)
    if arr.size == 0:
        return nan
    if axis is None:
        return builtins.sum(arr._buf[i] for i in range(arr.size)) / arr.size
    return sum(arr, axis=axis) / arr.shape[axis]


def all(x: Any, axis: Optional[int] = None) -> Any:  # noqa: A001
    arr = asarray(x)
    if axis is None:
        return builtins.all(builtins.bool(arr._buf[i]) for i in range(arr.size))
    if axis == 1 and arr.ndim == 2:
        rows, cols = arr.shape
        return array([builtins.all(builtins.bool(arr._buf[r * cols + c]) for c in range(cols)) for r in range(rows)], dtype=_bool_dtype)
    if axis == 0 and arr.ndim == 2:
        rows, cols = arr.shape
        return array([builtins.all(builtins.bool(arr._buf[r * cols + c]) for r in range(rows)) for c in range(cols)], dtype=_bool_dtype)
    raise NotImplementedError("unsupported axis for all")


def any(x: Any, axis: Optional[int] = None) -> Any:  # noqa: A001
    arr = asarray(x)
    if axis is None:
        return builtins.any(builtins.bool(arr._buf[i]) for i in range(arr.size))
    if axis == 1 and arr.ndim == 2:
        rows, cols = arr.shape
        return array([builtins.any(builtins.bool(arr._buf[r * cols + c]) for c in range(cols)) for r in range(rows)], dtype=_bool_dtype)
    if axis == 0 and arr.ndim == 2:
        rows, cols = arr.shape
        return array([builtins.any(builtins.bool(arr._buf[r * cols + c]) for r in range(rows)) for c in range(cols)], dtype=_bool_dtype)
    raise NotImplementedError("unsupported axis for any")


def diff(x: Any, n: int = 1) -> ndarray:
    arr = asarray(x)
    if arr.ndim != 1:
        raise NotImplementedError("diff supports 1D arrays in compat layer")
    vals = [arr._buf[i] for i in range(arr.size)]
    for _ in range(n):
        vals = [vals[i + 1] - vals[i] for i in range(builtins.max(0, len(vals) - 1))]
    return array(vals, dtype=arr.dtype)


def cumsum(x: Any) -> ndarray:
    arr = asarray(x)
    out = ndarray(arr.shape, dtype=arr.dtype)
    acc = 0.0 if arr.dtype.is_float else 0
    for i in range(arr.size):
        acc += arr._buf[i]
        out._buf[i] = arr.dtype.py_cast(acc)
    return out


def unique(x: Any) -> ndarray:
    return asarray(x).unique()


def allclose(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-8) -> builtins.bool:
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


def array_equal(a: Any, b: Any) -> builtins.bool:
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
    n = builtins.min(arr.shape[0], arr.shape[1])
    return builtins.sum(float(arr._buf[i * arr.shape[1] + i]) for i in range(n))


class _Linalg:
    @staticmethod
    def norm(x: Any, axis: Optional[int] = None, keepdims: builtins.bool = False) -> Any:
        arr = asarray(x)
        if axis is None:
            return math.sqrt(builtins.sum(float(arr._buf[i]) ** 2 for i in range(arr.size)))
        if axis == 1 and arr.ndim == 2:
            rows, cols = arr.shape
            vals = [math.sqrt(builtins.sum(float(arr._buf[r * cols + c]) ** 2 for c in range(cols))) for r in range(rows)]
            res = array(vals, dtype=float32 if arr.dtype == float32 else float64)
            return res.reshape((rows, 1)) if keepdims else res
        if axis == 0 and arr.ndim == 2:
            rows, cols = arr.shape
            vals = [math.sqrt(builtins.sum(float(arr._buf[r * cols + c]) ** 2 for r in range(rows))) for c in range(cols)]
            res = array(vals, dtype=float32 if arr.dtype == float32 else float64)
            return res.reshape((1, cols)) if keepdims else res
        raise NotImplementedError("unsupported axis for linalg.norm")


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
        return builtins.sum(aa._buf[i] * bb._buf[i] for i in range(aa.size))
    if aa.ndim == 2 and bb.ndim == 1:
        res = matmul(aa, bb.reshape((bb.size, 1))).ravel()
        if out is not None:
            out[:] = res
            return out
        return res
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

    def normal(self, loc: float = 0.0, scale: float = 1.0, size: Union[int, Tuple[int, ...]] = 1) -> ndarray:
        shape = (size,) if isinstance(size, int) else tuple(size)
        out = ndarray(shape, dtype=float64)
        for i in range(out.size):
            out._buf[i] = self._rng.gauss(loc, scale)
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
