"""
FAISS-compatible flat indexes backed by the flash_topk NKI kernel.

Storage trick: every database vector carries two extra "bias" rows and every query a
matching pair of ones, so a single inner product computes

    IP:  score = q.x + 0
    L2:  score = 2 q.x - ||x||^2            (then  D = ||q||^2 - score)
    pad: score = -1e30                       (unused capacity, never selected)

The bias is split into a hi/lo pair so -||x||^2 survives bf16 storage with ~16 bits of
mantissa. Capacity grows in fixed blocks and queries are padded to bucketed batch sizes,
so the kernel sees a small, stable set of shapes (one compile per shape).
"""

import os

import numpy as np

from .emulate import flash_topk_emulated

METRIC_INNER_PRODUCT = 0
METRIC_L2 = 1

PAD_BIAS = -1.0e30
INVALID_SCORE = -1.0e29
FLT_MAX = np.finfo(np.float32).max


def _div_ceil(n, d):
    return (n + d - 1) // d


def _bucket(n):
    """Pad query batches to 1, 2, 4, ..., 128, then multiples of 128."""
    if n <= 128:
        return 1 << max(0, (n - 1).bit_length())
    return _div_ceil(n, 128) * 128


def _resolve_backend(backend):
    if backend != "auto":
        return backend
    try:
        import nki  # noqa: F401
        import nki.isa  # noqa: F401
    except ImportError:
        return "emulate"
    return "neuron" if os.path.exists("/dev/neuron0") else "simulate"


def _make_runner(backend):
    if backend == "emulate":
        return flash_topk_emulated
    import nki
    from .kernels import flash_topk_kernel
    if backend == "simulate":
        sim = nki.simulate(flash_topk_kernel)
        return lambda q_t, db_t, **kw: sim(q_t, db_t, **kw)
    if backend == "neuron":
        return lambda q_t, db_t, **kw: nki.execute(flash_topk_kernel, q_t, db_t, **kw)
    raise ValueError(f"unknown backend {backend!r} (use auto, neuron, simulate, emulate)")


def merge_candidates(vals, pos, k, k8, chunk_w):
    """Top-k over per-chunk candidates -> (scores [Q, k] float32, ids [Q, k] int64, valid)."""
    assert k <= k8
    vals = np.asarray(vals, dtype=np.float32)
    pos = np.asarray(pos).astype(np.int64)
    M = vals.shape[1]
    gid = pos + (np.arange(M, dtype=np.int64) // k8) * chunk_w
    kk = min(k, M)
    top = np.argpartition(-vals, kk - 1, axis=1)[:, :kk]
    top_v = np.take_along_axis(vals, top, axis=1)
    order = np.argsort(-top_v, axis=1, kind="stable")
    S = np.take_along_axis(top_v, order, axis=1)
    I = np.take_along_axis(np.take_along_axis(gid, top, axis=1), order, axis=1)
    if kk < k:
        S = np.pad(S, ((0, 0), (0, k - kk)), constant_values=PAD_BIAS)
        I = np.pad(I, ((0, 0), (0, k - kk)), constant_values=-1)
    valid = S > INVALID_SCORE
    return S, I, valid


class IndexFlat:
    """
    Exact (brute-force) search on a NeuronCore, mirroring faiss.IndexFlat.

    Args:
        d: vector dimension
        metric: METRIC_INNER_PRODUCT or METRIC_L2
        backend: "auto" | "neuron" | "simulate" | "emulate"
        dtype: "bfloat16" (default) or "float32" storage / matmul precision
        chunk_w: kernel selection chunk (multiple of 512, <= 16384)
        block: capacity growth step, a multiple of chunk_w
    """

    def __init__(self, d, metric=METRIC_L2, backend="auto", dtype="bfloat16",
                 chunk_w=4096, block=65536):
        import ml_dtypes
        assert metric in (METRIC_INNER_PRODUCT, METRIC_L2)
        assert chunk_w % 512 == 0 and chunk_w <= 16384
        assert block % chunk_w == 0
        self.d = d
        self.metric_type = metric
        self.ntotal = 0
        self.is_trained = True
        self.chunk_w = chunk_w
        self.block = block
        self.dtype = {"bfloat16": ml_dtypes.bfloat16, "float32": np.float32}[dtype]
        self.backend = _resolve_backend(backend)
        self._run = _make_runner(self.backend)
        self.reset()

    # -- storage ---------------------------------------------------------------------

    def reset(self):
        self.ntotal = 0
        self._xb_t = self._empty(0)

    def _empty(self, cap):
        x = np.zeros((self.d + 2, cap), dtype=self.dtype)
        x[self.d, :] = PAD_BIAS
        return x

    def _ensure_capacity(self, n):
        cap = self._xb_t.shape[1]
        if n <= cap:
            return
        new_cap = _div_ceil(n, self.block) * self.block
        grown = self._empty(new_cap)
        grown[:, :cap] = self._xb_t
        self._xb_t = grown

    def add(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        assert x.ndim == 2 and x.shape[1] == self.d, x.shape
        n0, n = self.ntotal, x.shape[0]
        self._ensure_capacity(n0 + n)
        if self.metric_type == METRIC_L2:
            bias = -np.einsum("ij,ij->i", x, x)
        else:
            bias = np.zeros(n, np.float32)
        hi = bias.astype(self.dtype)
        lo = (bias - hi.astype(np.float32)).astype(self.dtype)
        self._xb_t[: self.d, n0:n0 + n] = x.T.astype(self.dtype)
        self._xb_t[self.d, n0:n0 + n] = hi
        self._xb_t[self.d + 1, n0:n0 + n] = lo
        self.ntotal += n

    def train(self, x):
        pass

    def reconstruct_n(self, i0, n):
        return self._xb_t[: self.d, i0:i0 + n].astype(np.float32).T.copy()

    def reconstruct(self, i):
        return self.reconstruct_n(i, 1)[0]

    # -- search ----------------------------------------------------------------------

    def search(self, x, k):
        x = np.ascontiguousarray(x, dtype=np.float32)
        assert x.ndim == 2 and x.shape[1] == self.d, x.shape
        nq = x.shape[0]
        missing = FLT_MAX if self.metric_type == METRIC_L2 else -FLT_MAX
        if self.ntotal == 0 or nq == 0:
            return np.full((nq, k), missing, np.float32), np.full((nq, k), -1, np.int64)

        k8 = max(8, _div_ceil(k, 8) * 8)
        alpha = 2.0 if self.metric_type == METRIC_L2 else 1.0
        q_aug = np.zeros((_bucket(nq), self.d + 2), np.float32)
        q_aug[:nq, : self.d] = alpha * x
        q_aug[:, self.d:] = 1.0
        q_t = np.ascontiguousarray(q_aug.T.astype(self.dtype))

        vals, pos = self._run(q_t, self._xb_t, k8=k8, chunk_w=self.chunk_w)
        S, I, valid = merge_candidates(np.asarray(vals)[:nq], np.asarray(pos)[:nq],
                                       k, k8, self.chunk_w)

        if self.metric_type == METRIC_L2:
            D = np.maximum(np.einsum("ij,ij->i", x, x)[:, None] - S, 0.0)
        else:
            D = S
        D = np.where(valid, D, missing).astype(np.float32)
        I = np.where(valid, I, -1).astype(np.int64)
        return D, I


class IndexFlatIP(IndexFlat):
    def __init__(self, d, **kw):
        super().__init__(d, metric=METRIC_INNER_PRODUCT, **kw)


class IndexFlatL2(IndexFlat):
    def __init__(self, d, **kw):
        super().__init__(d, metric=METRIC_L2, **kw)


# -- interop with faiss ------------------------------------------------------------------

def index_cpu_to_neuron(index, **kw):
    """Copy a faiss.IndexFlat{IP,L2} into a faiss_neuron index."""
    import faiss
    index = faiss.downcast_index(index)
    if not isinstance(index, faiss.IndexFlat):
        raise NotImplementedError(f"{type(index).__name__} is not supported yet (flat only)")
    metric = (METRIC_INNER_PRODUCT if index.metric_type == faiss.METRIC_INNER_PRODUCT
              else METRIC_L2)
    out = IndexFlat(index.d, metric=metric, **kw)
    if index.ntotal:
        out.add(index.reconstruct_n(0, index.ntotal))
    return out


def index_neuron_to_cpu(index):
    """Copy a faiss_neuron flat index back to a faiss CPU index (values are as stored)."""
    import faiss
    cls = faiss.IndexFlatIP if index.metric_type == METRIC_INNER_PRODUCT else faiss.IndexFlatL2
    out = cls(index.d)
    if index.ntotal:
        out.add(index.reconstruct_n(0, index.ntotal))
    return out
