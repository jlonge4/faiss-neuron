import importlib.util
import os

import ml_dtypes
import numpy as np
import pytest

import faiss_neuron as fn
from faiss_neuron.emulate import flash_topk_emulated
from faiss_neuron.index import merge_candidates

HAVE_FAISS = importlib.util.find_spec("faiss") is not None
HAVE_NKI = importlib.util.find_spec("nki") is not None and \
    importlib.util.find_spec("nki.isa") is not None


def data(seed, nb, nq, d, normalize=False):
    rng = np.random.default_rng(seed)
    xb = rng.standard_normal((nb, d)).astype(np.float32)
    xq = rng.standard_normal((nq, d)).astype(np.float32)
    if normalize:
        xb /= np.linalg.norm(xb, axis=1, keepdims=True)
        xq /= np.linalg.norm(xq, axis=1, keepdims=True)
    return xb, xq


def recall(I, I_ref):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(I, I_ref)])


def reference(xb, xq, k, metric):
    if metric == fn.METRIC_L2:
        s = -(((xq[:, None, :] - xb[None, :, :]) ** 2).sum(-1))
    else:
        s = xq @ xb.T
    I = np.argsort(-s, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(s, I, axis=1), I


# ---------------------------------------------------------------- kernel algorithm

@pytest.mark.parametrize("d,Q,N,k,cw", [
    (128, 4, 1000, 10, 512),     # ragged last chunk
    (200, 130, 2500, 16, 512),   # ragged d, Q > 128
    (768, 7, 9000, 5, 4096),     # k not a multiple of 8
])
def test_chunked_topk_is_exact(d, Q, N, k, cw):
    rng = np.random.default_rng(0)
    q_t = rng.standard_normal((d, Q)).astype(ml_dtypes.bfloat16)
    db_t = rng.standard_normal((d, N)).astype(ml_dtypes.bfloat16)
    k8 = max(8, -(-k // 8) * 8)
    vals, pos = flash_topk_emulated(q_t, db_t, k8=k8, chunk_w=cw)
    S, I, _ = merge_candidates(vals, pos, k, k8, cw)
    s = q_t.astype(np.float32).T @ db_t.astype(np.float32)
    I_ref = np.argsort(-s, axis=1, kind="stable")[:, :k]
    assert recall(I, I_ref) == 1.0
    np.testing.assert_allclose(S, np.take_along_axis(s, I_ref, axis=1), rtol=1e-6, atol=1e-5)


# ---------------------------------------------------------------- index behavior

@pytest.mark.parametrize("cls,metric", [(fn.IndexFlatIP, fn.METRIC_INNER_PRODUCT),
                                         (fn.IndexFlatL2, fn.METRIC_L2)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_index_matches_exact(cls, metric, dtype):
    xb, xq = data(1, 3000, 37, 96, normalize=(metric == fn.METRIC_INNER_PRODUCT))
    index = cls(96, backend="emulate", dtype=dtype, chunk_w=512, block=1024)
    index.add(xb[:1700])
    index.add(xb[1700:])          # exercises capacity growth
    assert index.ntotal == 3000
    D, I = index.search(xq, 10)
    D_ref, I_ref = reference(xb, xq, 10, metric)
    if dtype == "float32":
        assert recall(I, I_ref) == 1.0
        if metric == fn.METRIC_L2:
            np.testing.assert_allclose(D, -D_ref, rtol=1e-4, atol=1e-3)
        else:
            np.testing.assert_allclose(D, D_ref, rtol=1e-4, atol=1e-4)
    else:
        assert recall(I, I_ref) > 0.95  # bf16 storage reorders near-ties


def test_fewer_vectors_than_k():
    xb, xq = data(2, 5, 3, 16)
    index = fn.IndexFlatL2(16, backend="emulate", dtype="float32", chunk_w=512, block=512)
    index.add(xb)
    D, I = index.search(xq, 8)
    assert (I[:, :5] >= 0).all() and (I[:, 5:] == -1).all()
    assert (D[:, 5:] == np.finfo(np.float32).max).all()


def test_empty_index():
    index = fn.IndexFlatIP(8, backend="emulate")
    D, I = index.search(np.zeros((2, 8), np.float32), 3)
    assert (I == -1).all()


@pytest.mark.skipif(not HAVE_FAISS, reason="faiss not installed")
@pytest.mark.parametrize("faiss_cls", ["IndexFlatL2", "IndexFlatIP"])
def test_against_faiss_cpu(faiss_cls):
    import faiss
    xb, xq = data(3, 5000, 64, 128)
    cpu = getattr(faiss, faiss_cls)(128)
    cpu.add(xb)
    D_ref, I_ref = cpu.search(xq, 20)
    neu = fn.index_cpu_to_neuron(cpu, backend="emulate", dtype="float32",
                                 chunk_w=1024, block=4096)
    D, I = neu.search(xq, 20)
    assert recall(I, I_ref) == 1.0
    np.testing.assert_allclose(D, D_ref, rtol=1e-4, atol=1e-3)
    back = fn.index_neuron_to_cpu(neu)
    assert back.ntotal == cpu.ntotal


REQUIRE_NKI = os.environ.get("FAISS_NEURON_REQUIRE_NKI") == "1"


@pytest.mark.skipif(not HAVE_NKI and not REQUIRE_NKI, reason="nki not installed")
@pytest.mark.parametrize("d,Q,N,k8,cw", [
    (128, 8, 1024, 8, 512),      # smallest: one K tile, two chunks
    (200, 130, 2600, 16, 1024),  # ragged d, two query tiles, ragged last chunk
])
def test_nki_kernel_simulator(d, Q, N, k8, cw):
    import nki
    from faiss_neuron.kernels import flash_topk_kernel
    rng = np.random.default_rng(5)
    q_t = rng.standard_normal((d, Q)).astype(ml_dtypes.bfloat16)
    db_t = rng.standard_normal((d, N)).astype(ml_dtypes.bfloat16)
    vals, pos = nki.simulate(flash_topk_kernel)(q_t, db_t, k8=k8, chunk_w=cw)
    S, I, _ = merge_candidates(np.asarray(vals), np.asarray(pos), k8, k8, cw)
    s = q_t.astype(np.float32).T @ db_t.astype(np.float32)
    I_ref = np.argsort(-s, axis=1, kind="stable")[:, :k8]
    assert recall(I, I_ref) > 0.99
    np.testing.assert_allclose(S, np.take_along_axis(s, I_ref, axis=1), rtol=1e-3, atol=1e-2)


@pytest.mark.skipif(not HAVE_NKI and not REQUIRE_NKI, reason="nki not installed")
def test_nki_simulator():
    xb, xq = data(4, 9000, 32, 256, normalize=True)
    index = fn.IndexFlatIP(256, backend="simulate", dtype="bfloat16", chunk_w=4096, block=4096)
    index.add(xb)
    D, I = index.search(xq, 10)
    _, I_ref = reference(xb, xq, 10, fn.METRIC_INNER_PRODUCT)
    assert recall(I, I_ref) > 0.95
