"""
Tests for NanoGEMM hybrid routing, built-in NumPy compatibility layer,
drop-in NumPy acceleration, non-contiguous/float64 safety, and multi-threaded execution.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest

import nanogemm as ng
from nanogemm import _compat_np


def test_builtin_np_exposure():
    assert ng.np is not None
    assert ng.numpy is ng.np
    assert isinstance(ng.numpy_version(), str)
    assert len(ng.numpy_version()) > 0
    arr = ng.np.array([[1.0, 2.0], [3.0, 4.0]], dtype=ng.np.float32)
    res = ng.matmul(arr, arr)
    assert res.shape == (2, 2)
    assert pytest.approx(float(res[0, 0]), rel=1e-4) == 7.0
    assert pytest.approx(float(res[1, 1]), rel=1e-4) == 22.0


def test_compat_np_layer_directly():
    a = _compat_np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=_compat_np.float32)
    b = _compat_np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=_compat_np.float32)
    c = ng.matmul(a, b)
    assert isinstance(c, _compat_np.ndarray)
    assert c.shape == (2, 2)
    assert pytest.approx(c[0, 0], rel=1e-4) == 58.0
    assert pytest.approx(c[0, 1], rel=1e-4) == 64.0
    assert pytest.approx(c[1, 0], rel=1e-4) == 139.0
    assert pytest.approx(c[1, 1], rel=1e-4) == 154.0

    # @ operator on NanoArray
    c2 = a @ b
    assert _compat_np.allclose(c, c2, atol=1e-4)

    # sgemm on NanoArray
    c_init = _compat_np.ones((2, 2), dtype=_compat_np.float32)
    s = ng.sgemm(a, b, alpha=2.0, beta=0.5, c=c_init)
    assert pytest.approx(s[0, 0], rel=1e-4) == 116.5

    # int8 on NanoArray
    ai8 = _compat_np.array([[1, 2], [3, 4]], dtype=_compat_np.int8)
    bi8 = _compat_np.array([[5, 6], [7, 8]], dtype=_compat_np.int8)
    ci32 = ng.matmul_int8(ai8, bi8)
    assert ci32.tolist() == [[19, 22], [43, 50]]

    # score_batch on NanoArray (1D weights & 2D multi-weights with array bias)
    scores = ng.score_batch(
        _compat_np.array([[1.0, 0.5, -1.0], [2.0, -1.0, 0.0]], dtype=_compat_np.float32),
        _compat_np.array([0.5, 1.0, -0.5], dtype=_compat_np.float32),
        bias=0.2,
        activation="sigmoid",
    )
    assert isinstance(scores, _compat_np.ndarray)
    assert len(scores) == 2
    assert pytest.approx(float(scores[0]), rel=1e-3) == 0.84553

    multi_scores = ng.score_batch(
        _compat_np.ones((3, 2), dtype=_compat_np.float32),
        _compat_np.ones((2, 2), dtype=_compat_np.float32),
        bias=_compat_np.array([0.5, 1.0], dtype=_compat_np.float32),
        activation="linear",
    )
    assert multi_scores.shape == (3, 2)
    assert pytest.approx(float(multi_scores[0, 0]), rel=1e-4) == 2.5
    assert pytest.approx(float(multi_scores[0, 1]), rel=1e-4) == 3.0


def test_compat_np_scientific_helpers():
    arr = _compat_np.array([1.0, -2.0, 3.0, _compat_np.nan], dtype=_compat_np.float64)
    assert _compat_np.isfinite(1.5) is True
    assert _compat_np.isfinite(_compat_np.nan) is False
    assert _compat_np.isnan(_compat_np.nan) is True
    assert bool(_compat_np.isfinite(arr).all()) is False
    assert bool(_compat_np.isnan(arr).any()) is True

    clean = _compat_np.array([1.0, -2.0, 3.0, 4.0], dtype=_compat_np.float64)
    pos = _compat_np.where(clean > 0, clean, 0.0)
    assert pos.tolist() == [1.0, 0.0, 3.0, 4.0]
    assert pytest.approx(_compat_np.mean(pos)) == 2.0
    assert _compat_np.diff(clean).tolist() == [-3.0, 5.0, 1.0]

    # Boolean mask indexing and assignment
    mask = clean < 0
    assert clean[mask].tolist() == [-2.0]
    clean[mask] = 0.0
    assert clean.tolist() == [1.0, 0.0, 3.0, 4.0]

    # Scalar type checks & shares_memory / copyto / linalg.norm(axis=1, keepdims=True)
    assert _compat_np.isscalar(3.14)
    assert isinstance(_compat_np.floating(1.0), _compat_np.floating)
    assert isinstance(_compat_np.integer(1), _compat_np.integer)
    assert isinstance(_compat_np.bool_(True), _compat_np.bool_)
    view = clean.reshape((2, 2))
    assert _compat_np.shares_memory(clean, view)
    norms = _compat_np.linalg.norm(view, axis=1, keepdims=True)
    assert norms.shape == (2, 1)
    assert pytest.approx(float(norms[0, 0]), rel=1e-4) == 1.0
    assert pytest.approx(float(norms[1, 0]), rel=1e-4) == 5.0
    assert _compat_np.maximum(0.0, _compat_np.array([-1.0, 2.0])).tolist() == [0.0, 2.0]
    assert _compat_np.minimum(1.0, _compat_np.array([-1.0, 2.0])).tolist() == [-1.0, 1.0]


def test_hybrid_routing_decisions():
    small = ng.route_info(32, 32, 32)
    assert small["engine"] == "nanogemm"

    int8_large = ng.route_info(256, 256, 256, dtype="int8")
    assert int8_large["engine"] == "nanogemm"

    large = ng.route_info(256, 256, 256)
    if ng.has_numpy():
        assert large["engine"] == "numpy"
    else:
        assert large["engine"] == "nanogemm"


def test_non_contiguous_and_float64_safety():
    np = pytest.importorskip("numpy")
    A = np.arange(12, dtype=np.float32).reshape(3, 4)
    B = np.arange(12, dtype=np.float32).reshape(3, 4).T  # Fortran-order / non-contiguous (4, 3)

    expected = A @ B
    for bk in ("auto", "nanogemm"):
        actual = ng.matmul(A, B, backend=bk)
        assert np.allclose(actual, expected, atol=1e-4)

    # float64 preservation in auto mode and safe conversion in nanogemm mode
    A64 = np.random.randn(16, 16).astype(np.float64)
    B64 = np.random.randn(16, 16).astype(np.float64)
    res_auto = ng.matmul(A64, B64, backend="auto")
    assert res_auto.dtype == np.float64
    assert np.allclose(res_auto, A64 @ B64, atol=1e-10)

    res_ng = ng.matmul(A64, B64, backend="nanogemm")
    assert np.allclose(res_ng, (A64 @ B64).astype(np.float32), atol=1e-3)


def test_accelerate_numpy_context_and_calibrate():
    np = pytest.importorskip("numpy")
    old_crossover = ng.get_crossover_ops()
    try:
        calibrated = ng.calibrate(sizes=(16, 32, 64, 128), iters=30)
        assert calibrated > 0

        A_small = np.random.randn(16, 16).astype(np.float32)
        B_small = np.random.randn(16, 16).astype(np.float32)
        A_large = np.random.randn(192, 192).astype(np.float32)
        B_large = np.random.randn(192, 192).astype(np.float32)

        ref_small = A_small @ B_small
        ref_large = A_large @ B_large

        assert not ng.is_numpy_accelerated()
        with ng.accelerated_numpy():
            assert ng.is_numpy_accelerated()
            assert np.allclose(np.matmul(A_small, B_small), ref_small, atol=1e-4)
            assert np.allclose(np.dot(A_small, B_small), ref_small, atol=1e-4)
            assert np.allclose(np.matmul(A_large, B_large), ref_large, atol=1e-3)
        assert not ng.is_numpy_accelerated()
    finally:
        ng.restore_numpy()
        ng.set_crossover_ops(old_crossover)


def test_multithreaded_concurrent_gemm():
    a_list = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    b_list = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]

    def worker(_):
        res = ng.matmul(a_list, b_list)
        assert pytest.approx(res[0][0], rel=1e-4) == 58.0
        assert pytest.approx(res[1][1], rel=1e-4) == 154.0
        return res[1][0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(16)))
    assert all(pytest.approx(v, rel=1e-4) == 139.0 for v in results)
