# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# @nolint

"""
Neuron (AWS Trainium / Inferentia) indexes for Faiss.

This module plays the role gpu_wrappers.py and faiss/gpu play upstream. The API
mirrors the GPU one:

    res = faiss.StandardNeuronResources()
    index = faiss.NeuronIndexFlatL2(res, d)           # or NeuronIndexFlatIP
    index.add(xb)
    D, I = index.search(xq, k)

    index = faiss.index_cpu_to_neuron(res, 0, cpu_index)
    cpu_index = faiss.index_neuron_to_cpu(index)
    D, I = faiss.knn_neuron(res, xq, xb, k)

Search runs flash_topk_kernel (neuron_kernels.py): a fused NKI kernel that scores
database chunks on the TensorEngine and selects per-chunk top-k on the VectorEngine,
so the [nq, nb] distance matrix never leaves the NeuronCore. Candidates are merged on
the host.

Backends (StandardNeuronResources(backend=...)):
  "neuron"   nki.execute on a NeuronCore (default when /dev/neuron0 exists)
  "simulate" nki.simulate, the NKI CPU simulator (default when only nki is installed)
  "emulate"  NumPy mirror of the kernel (default when nki is not installed)

Storage: each database vector carries two extra bias rows and each query a pair of
ones, so one inner product gives
    IP:  q.x
    L2:  2 q.x - |x|^2        (D = |q|^2 - score)
    pad: -1e30                 (unused capacity, never selected)
The bias is stored as a hi/lo pair so |x|^2 survives bf16. Capacity grows in fixed
blocks and query batches are bucketed, so the kernel compiles for few shapes.
"""

import os

import numpy as np

from faiss.loader import *

###########################################
# Neuron resources and configuration
###########################################

_PAD_BIAS = -1.0e30
_INVALID_SCORE = -1.0e29
_FLT_MAX = float(np.finfo(np.float32).max)


def _div_ceil(n, d):
    return (n + d - 1) // d


def _nki_available():
    try:
        import nki  # noqa: F401
        import nki.isa  # noqa: F401
    except ImportError:
        return False
    return True


def get_num_neurons():
    """Number of Neuron devices visible on this host (0 if none)."""
    try:
        return sum(
            1 for f in os.listdir("/dev")
            if f.startswith("neuron") and f[6:].isdigit()
        )
    except OSError:
        return 0


class StandardNeuronResources:
    """Resources object for Neuron indexes (analog of StandardGpuResources).

    backend: "auto" | "neuron" | "simulate" | "emulate"
    """

    def __init__(self, backend="auto"):
        if backend == "auto":
            if not _nki_available():
                backend = "emulate"
            elif get_num_neurons() > 0:
                backend = "neuron"
            else:
                backend = "simulate"
        if backend not in ("neuron", "simulate", "emulate"):
            raise ValueError(
                f"unknown Neuron backend {backend!r} "
                "(use auto, neuron, simulate or emulate)")
        self.backend = backend
        self._runner = None

    def getBackend(self):
        return self.backend

    def _run_flash_topk(self, q_t, db_t, k8, chunk_w):
        if self._runner is None:
            if self.backend == "emulate":
                from faiss.neuron_emulate import flash_topk_emulated
                self._runner = flash_topk_emulated
            else:
                import nki
                from faiss.neuron_kernels import flash_topk_kernel
                if self.backend == "simulate":
                    sim = nki.simulate(flash_topk_kernel)
                    self._runner = lambda q, db, **kw: sim(q, db, **kw)
                else:
                    self._runner = lambda q, db, **kw: nki.execute(
                        flash_topk_kernel, q, db, **kw)
        vals, pos = self._runner(q_t, db_t, k8=k8, chunk_w=chunk_w)
        return np.asarray(vals), np.asarray(pos)


class NeuronIndexConfig:
    """Configuration for Neuron indexes (analog of GpuIndexConfig)."""

    def __init__(self):
        self.device = 0
        self.storage_dtype = "bfloat16"   # or "float32"
        self.chunk_w = 4096               # kernel selection chunk, multiple of 512
        self.block = 65536                # capacity growth step, multiple of chunk_w


class NeuronIndexFlatConfig(NeuronIndexConfig):
    pass


class NeuronClonerOptions:
    """Options for index_cpu_to_neuron (analog of GpuClonerOptions)."""

    def __init__(self):
        self.storage_dtype = "bfloat16"
        self.verbose = False


###########################################
# Neuron indexes
###########################################


def _bucket(n):
    """Pad query batches to 1, 2, 4, ..., 128, then multiples of 128."""
    if n <= 128:
        return 1 << max(0, (n - 1).bit_length())
    return _div_ceil(n, 128) * 128


def _merge_candidates(vals, pos, k, k8, chunk_w):
    """Final top-k over per-chunk candidates -> (scores, ids, valid)."""
    nq, M = vals.shape
    gid = pos.astype(np.int64) + (np.arange(M, dtype=np.int64) // k8) * chunk_w
    kk = min(k, M)
    top = np.argpartition(-vals, kk - 1, axis=1)[:, :kk]
    top_v = np.take_along_axis(vals, top, axis=1)
    order = np.argsort(-top_v, axis=1, kind="stable")
    S = np.take_along_axis(top_v, order, axis=1)
    I = np.take_along_axis(np.take_along_axis(gid, top, axis=1), order, axis=1)
    if kk < k:
        S = np.pad(S, ((0, 0), (0, k - kk)), constant_values=_PAD_BIAS)
        I = np.pad(I, ((0, 0), (0, k - kk)), constant_values=-1)
    return S, I, S > _INVALID_SCORE


class NeuronIndexFlat:
    """Exact search on a NeuronCore (analog of GpuIndexFlat).

    NeuronIndexFlat(res, d, metric=METRIC_L2, config=None)
    NeuronIndexFlat(res, cpu_index_flat, config=None)   # copies the CPU index
    """

    def __init__(self, res, d_or_index, metric=None, config=None):
        if isinstance(metric, NeuronIndexConfig):
            metric, config = None, metric
        if config is None:
            config = NeuronIndexFlatConfig()
        if config.chunk_w % 512 != 0 or not 512 <= config.chunk_w <= 16384:
            raise ValueError("chunk_w must be a multiple of 512 in [512, 16384]")
        if config.block % config.chunk_w != 0:
            raise ValueError("block must be a multiple of chunk_w")
        if config.storage_dtype == "bfloat16":
            import ml_dtypes
            self._dtype = ml_dtypes.bfloat16
        elif config.storage_dtype == "float32":
            self._dtype = np.float32
        else:
            raise ValueError("storage_dtype must be 'bfloat16' or 'float32'")
        self._res = res
        self._config = config
        self.verbose = False
        self.is_trained = True

        cpu_index = None
        if isinstance(d_or_index, Index):
            cpu_index = downcast_index(d_or_index)
            if not isinstance(cpu_index, IndexFlat):
                raise RuntimeError("NeuronIndexFlat can only copy an IndexFlat")
            d = cpu_index.d
            if metric is None:
                metric = cpu_index.metric_type
        else:
            d = int(d_or_index)
        if metric is None:
            metric = METRIC_L2
        if metric not in (METRIC_L2, METRIC_INNER_PRODUCT):
            raise RuntimeError(
                "NeuronIndexFlat supports METRIC_L2 and METRIC_INNER_PRODUCT")
        self.d = d
        self.metric_type = metric
        self.reset()
        if cpu_index is not None:
            self.copyFrom(cpu_index)

    # -- Index API --------------------------------------------------------

    def getDevice(self):
        return self._config.device

    def getResources(self):
        return self._res

    def train(self, x):
        pass

    def reset(self):
        self.ntotal = 0
        self._xb_t = self._empty(0)

    def add(self, x):
        x = np.ascontiguousarray(x, dtype="float32")
        n, d = x.shape
        assert d == self.d
        n0 = self.ntotal
        self._reserve(n0 + n)
        if self.metric_type == METRIC_L2:
            bias = -np.einsum("ij,ij->i", x, x)
        else:
            bias = np.zeros(n, dtype="float32")
        hi = bias.astype(self._dtype)
        lo = (bias - hi.astype("float32")).astype(self._dtype)
        self._xb_t[:d, n0:n0 + n] = x.T.astype(self._dtype)
        self._xb_t[d, n0:n0 + n] = hi
        self._xb_t[d + 1, n0:n0 + n] = lo
        self.ntotal = n0 + n

    def add_with_ids(self, x, ids):
        raise RuntimeError(
            "add_with_ids not implemented for this type of index; "
            "wrap it with an id map on the CPU side")

    def search(self, x, k, *, params=None, D=None, I=None):
        if params is not None:
            raise RuntimeError("search params not supported for NeuronIndexFlat")
        x = np.ascontiguousarray(x, dtype="float32")
        n, d = x.shape
        assert d == self.d
        assert k > 0
        missing = _FLT_MAX if self.metric_type == METRIC_L2 else -_FLT_MAX
        Dout = np.full((n, k), missing, dtype="float32")
        Iout = np.full((n, k), -1, dtype="int64")
        if self.ntotal > 0 and n > 0:
            k8 = _div_ceil(k, 8) * 8
            alpha = 2.0 if self.metric_type == METRIC_L2 else 1.0
            q = np.zeros((_bucket(n), d + 2), dtype="float32")
            q[:n, :d] = alpha * x
            q[:, d:] = 1.0
            q_t = np.ascontiguousarray(q.T.astype(self._dtype))
            vals, pos = self._res._run_flash_topk(
                q_t, self._xb_t, k8, self._config.chunk_w)
            S, Ires, valid = _merge_candidates(
                vals[:n].astype("float32"), pos[:n], k, k8, self._config.chunk_w)
            if self.metric_type == METRIC_L2:
                Dres = np.maximum(np.einsum("ij,ij->i", x, x)[:, None] - S, 0)
            else:
                Dres = S
            Dout[valid] = Dres[valid]
            Iout[valid] = Ires[valid]
        if D is None:
            D = Dout
        else:
            assert D.shape == (n, k)
            D[:] = Dout
        if I is None:
            I = Iout
        else:
            assert I.shape == (n, k)
            I[:] = Iout
        return D, I

    def range_search(self, x, thresh, *, params=None):
        raise RuntimeError("range_search not implemented for NeuronIndexFlat")

    def reconstruct(self, key):
        return self.reconstruct_n(key, 1)[0]

    def reconstruct_n(self, n0=0, ni=-1):
        if ni == -1:
            ni = self.ntotal - n0
        assert 0 <= n0 and n0 + ni <= self.ntotal
        return np.ascontiguousarray(
            self._xb_t[:self.d, n0:n0 + ni].astype("float32").T)

    def copyFrom(self, index):
        index = downcast_index(index)
        assert isinstance(index, IndexFlat)
        assert index.d == self.d
        self.metric_type = index.metric_type
        self.reset()
        if index.ntotal > 0:
            self.add(index.reconstruct_n(0, index.ntotal))

    def copyTo(self, index):
        index = downcast_index(index)
        assert isinstance(index, IndexFlat)
        index.reset()
        index.d = self.d
        index.metric_type = self.metric_type
        index.ntotal = 0
        if self.ntotal > 0:
            index.add(self.reconstruct_n(0, self.ntotal))

    # -- storage ----------------------------------------------------------

    def _empty(self, cap):
        x = np.zeros((self.d + 2, cap), dtype=self._dtype)
        x[self.d, :] = _PAD_BIAS
        return x

    def _reserve(self, n):
        cap = self._xb_t.shape[1]
        if n <= cap:
            return
        block = self._config.block
        new = self._empty(_div_ceil(n, block) * block)
        new[:, :cap] = self._xb_t
        self._xb_t = new


class NeuronIndexFlatL2(NeuronIndexFlat):
    def __init__(self, res, d_or_index, config=None):
        NeuronIndexFlat.__init__(self, res, d_or_index, METRIC_L2, config)


class NeuronIndexFlatIP(NeuronIndexFlat):
    def __init__(self, res, d_or_index, config=None):
        NeuronIndexFlat.__init__(
            self, res, d_or_index, METRIC_INNER_PRODUCT, config)


###########################################
# Cloning and brute-force search
###########################################


def index_cpu_to_neuron(provider, device, index, options=None):
    """Copy a CPU index to a Neuron device (analog of index_cpu_to_gpu)."""
    index = downcast_index(index)
    if not isinstance(index, IndexFlat):
        raise RuntimeError(
            f"{type(index).__name__} is not implemented on Neuron "
            "(supported: IndexFlat, IndexFlatL2, IndexFlatIP)")
    config = NeuronIndexFlatConfig()
    config.device = device
    if options is not None:
        config.storage_dtype = options.storage_dtype
    return NeuronIndexFlat(provider, index, None, config)


def index_neuron_to_cpu(neuron_index):
    """Copy a Neuron index back to a CPU index (analog of index_gpu_to_cpu)."""
    if isinstance(neuron_index, NeuronIndexFlat):
        index = IndexFlat(neuron_index.d, neuron_index.metric_type)
        neuron_index.copyTo(index)
        return index
    raise RuntimeError(f"{type(neuron_index).__name__} is not a Neuron index")


def knn_neuron(res, xq, xb, k, D=None, I=None, metric=METRIC_L2, device=0):
    """Brute-force k-NN on a NeuronCore (analog of knn_gpu)."""
    config = NeuronIndexFlatConfig()
    config.device = device
    xb = np.ascontiguousarray(xb, dtype="float32")
    index = NeuronIndexFlat(res, xb.shape[1], metric, config)
    index.add(xb)
    return index.search(xq, k, D=D, I=I)
