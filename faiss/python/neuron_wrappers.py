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

Storage. The database is a list of fixed-size segments, each stored transposed
as [d + 2, segment]. The two extra rows carry -|x|^2 (L2) or 0 (IP) as a bf16
hi/lo pair, and -1e30 in unused slots; queries carry a matching pair of ones,
so one inner product gives
    IP:  q.x
    L2:  2 q.x - |x|^2        (D = |q|^2 - score)
    pad: -1e30                 (never selected)
On the "neuron" backend every segment is a torch tensor on the Neuron
device (torch-neuronx), copied there once; a search only uploads the queries.

Search. flash_topk_kernel (neuron_kernels.py) runs once per segment and
returns the segment's top k8 per query. The host merges segments.
torch-neuronx compiles the kernel once per shape and caches it.
"""

import os

import numpy as np

from faiss.loader import *

###########################################
# Neuron resources and configuration
###########################################

_PAD_BIAS = -1.0e30
_INVALID_SCORE = -1.0e29
# Host threads that drive the NeuronCores during a search.
_SEARCH_WORKERS = int(os.environ.get("FAISS_NEURON_SEARCH_WORKERS", "4"))
_FLT_MAX = float(np.finfo(np.float32).max)
# Above this fraction of rechecked queries in a batch, the next _EXACT_BATCHES
# batches keep k8 results per chunk instead of chunk_candidates.
_RECHECK_LIMIT = 0.1
_EXACT_BATCHES = 64

# Per-partition SBUF bytes the kernel may use (nl.tile_size.sbuf_fmax_bytes on
# trn2). The kernel checks the real value at compile time; this copy lets the
# host size query batches without compiling.
_SBUF_FMAX_BYTES = 212984
_MAX_QUERY_BATCH = 1024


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


def get_num_neuron_cores():
    """Number of logical NeuronCores torch-neuronx can use (0 if none)."""
    try:
        import torch
        import torch_neuronx  # noqa: F401
        return int(torch.neuron.device_count())
    except Exception:
        return 0


def _to_torch(a):
    """numpy (float32 or ml_dtypes.bfloat16) -> torch tensor with the same bytes."""
    import torch
    if a.dtype.itemsize == 2:
        return torch.from_numpy(np.ascontiguousarray(a).view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(a))


def _join_programs(vals, ids, Q, S, G, k8):
    """Kernel output (vals [G*P*Q, k8+1], ids [G*P*Q, k8]) -> G triples
    (scores [Q, P*k8], ids [Q, P*k8], m [Q]), one per segment, with ids
    relative to the segment start; m is the largest kc-th best chunk score.

    The kernel runs as P programs (one per physical core, P=2 under LNC=2);
    for segment g, program p scans columns p*S/P .. (p+1)*S/P and writes rows
    (g*P + p)*Q .. +Q-1.
    """
    n_prog = vals.shape[0] // (G * Q)
    vals = vals.reshape(G, n_prog, Q, k8 + 1)
    ids = ids.astype(np.int64).reshape(G, n_prog, Q, k8)
    ids = ids + (np.arange(n_prog) * (S // n_prog))[None, :, None, None]
    return [(np.hstack(list(v[..., :k8])), np.hstack(list(i)), v[..., k8].max(axis=0))
            for v, i in zip(vals, ids)]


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
        # Kernel programs per launch: one per physical core of the logical core.
        self.lnc = 1 if backend == "emulate" else int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1"))
        self._simulated = None

    def getBackend(self):
        return self.backend

    def _upload(self, host, device):
        """Copy a host array to a NeuronCore's memory (torch-neuronx)."""
        import torch_neuronx  # noqa: F401  (registers the "neuron" device)
        return _to_torch(host).to(f"neuron:{device}")

    def _launch(self, q_t, db, k8, chunk_w, seg, kc, q_dev=None):
        """Start the kernel on the segments in db ([d, G*seg], a host array or,
        for the neuron backend, a device tensor). On a NeuronCore this returns
        device tensors without waiting, so several launches can queue up."""
        if self.backend == "emulate":
            from faiss.neuron_emulate import flash_topk_emulated
            out = []
            for g0 in range(0, db.shape[1], seg):
                v, i = flash_topk_emulated(q_t, db[:, g0:g0 + seg], k8=k8, chunk_w=chunk_w, kc=kc)
                out.append((v[:, :k8], i, v[:, k8]))
            return out
        if self.backend == "simulate":
            if self._simulated is None:
                import nki
                from faiss.neuron_kernels import flash_topk_kernel
                self._simulated = nki.simulate(flash_topk_kernel)
            vals, ids = self._simulated(q_t, db, k8=k8, chunk_w=chunk_w, seg=seg, kc=kc)
            return _join_programs(np.asarray(vals), np.asarray(ids), q_t.shape[1], seg,
                                  db.shape[1] // seg, k8)
        if q_dev is None:
            q_dev = _to_torch(q_t).to(db.device)
        from faiss.neuron_kernels import flash_topk_kernel
        return flash_topk_kernel(q_dev, db, k8=k8, chunk_w=chunk_w, seg=seg, kc=kc)

    def _finish(self, launched, Q, seg, G, k8):
        """Wait for a _launch result; returns one (scores, ids, m) triple per segment."""
        if self.backend != "neuron":
            return launched
        vals, ids = launched
        return _join_programs(vals.cpu().numpy(), ids.cpu().numpy(), Q, seg, G, k8)

    def _pool(self, n):
        """Thread pool with n workers, kept across searches."""
        pool = getattr(self, "_executor", None)
        if pool is None or pool._max_workers != n:
            from concurrent.futures import ThreadPoolExecutor
            if pool is not None:
                pool.shutdown(wait=False)
            pool = self._executor = ThreadPoolExecutor(n, thread_name_prefix="faiss-neuron")
        return pool


class NeuronIndexConfig:
    """Configuration for Neuron indexes (analog of GpuIndexConfig)."""

    def __init__(self):
        self.device = 0                   # logical NeuronCore
        self.devices = None               # list of NeuronCores to shard over; overrides device
        self.storage_dtype = "bfloat16"   # or "float32"
        self.chunk_w = 4096               # vectors per selection chunk, multiple of 512
        self.segment = 262144             # vectors per segment, multiple of chunk_w
        self.segments_per_call = None     # segments of one NeuronCore per kernel launch;
                                          # None: 4 when sharded over several cores, else 1
        self.chunk_candidates = 8         # results kept per chunk before the merge; 0 = k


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


class _Segment:
    """One fixed-size slice of the database (host copy) and its NeuronCore."""

    def __init__(self, d, size, dtype, device):
        self.host = np.zeros((d + 2, size), dtype=dtype)
        self.host[d, :] = _PAD_BIAS
        self.device = device
        self.dirty = True


def _query_buckets(q_max):
    """Padded query batch sizes the kernel is compiled for."""
    buckets = [16, 128]
    b = 256
    while b < q_max:
        buckets.append(b)
        b *= 2
    return sorted({x for x in buckets if x < q_max} | {q_max})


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
        if config.segment % config.chunk_w != 0:
            raise ValueError("segment must be a multiple of chunk_w")
        if config.storage_dtype == "bfloat16":
            import ml_dtypes
            self._dtype = np.dtype(ml_dtypes.bfloat16)
        elif config.storage_dtype == "float32":
            self._dtype = np.dtype(np.float32)
        else:
            raise ValueError("storage_dtype must be 'bfloat16' or 'float32'")
        self._res = res
        self._config = config
        self.verbose = False
        self.is_trained = True
        self.n_rechecked = 0   # queries searched again because a chunk kept too few results
        self._exact_batches = 0  # batches left that skip chunk_candidates (see search)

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
        return self._devices()[0]

    def getDevices(self):
        return self._devices()

    def _devices(self):
        devices = self._config.devices
        return list(devices) if devices else [self._config.device]

    def getResources(self):
        return self._res

    def train(self, x):
        pass

    def reset(self):
        self.ntotal = 0
        self._segments = []
        self._dev_groups = {}   # tuple of segment numbers -> device tensor [d+2, G*segment]

    def add(self, x):
        x = np.ascontiguousarray(x, dtype="float32")
        n, d = x.shape
        assert d == self.d
        seg_size = self._config.segment
        stored = x.astype(self._dtype)
        if self.metric_type == METRIC_L2:
            # Norm of the stored (rounded) vector, so D matches reconstruct().
            xs = stored.astype("float32")
            bias = -np.einsum("ij,ij->i", xs, xs)
        else:
            bias = np.zeros(n, dtype="float32")
        hi = bias.astype(self._dtype)
        lo = (bias - hi.astype("float32")).astype(self._dtype)
        i = 0
        while i < n:
            pos = self.ntotal % seg_size
            if pos == 0:
                # Segments go round-robin over the NeuronCores.
                devices = self._devices()
                device = devices[len(self._segments) % len(devices)]
                self._segments.append(_Segment(d, seg_size, self._dtype, device))
            seg = self._segments[-1]
            m = min(n - i, seg_size - pos)
            seg.host[:d, pos:pos + m] = stored[i:i + m].T
            seg.host[d, pos:pos + m] = hi[i:i + m]
            seg.host[d + 1, pos:pos + m] = lo[i:i + m]
            seg.dirty = True
            self.ntotal += m
            i += m

    def add_with_ids(self, x, ids):
        raise RuntimeError(
            "add_with_ids not implemented for this type of index; "
            "wrap it with an id map on the CPU side")

    def _kernel_shape(self, k8):
        """(chunk_w, max queries per call) that fit in SBUF.

        chunk_w starts at config.chunk_w and is halved until 128 queries fit
        (fp32 storage at large d needs this) and the segment's chunks split
        evenly over the kernel's programs; then the query batch grows in steps
        of 128 up to _MAX_QUERY_BATCH.
        """
        from faiss.neuron_kernels import sbuf_bytes_per_partition
        itemsize = self._dtype.itemsize
        seg = self._config.segment

        def fits(q, cw):
            return sbuf_bytes_per_partition(
                self.d + 2, q, seg, k8, cw, itemsize, self._res.lnc) <= _SBUF_FMAX_BYTES

        n_prog = self._res.lnc
        chunk_w = self._config.chunk_w
        while ((not fits(128, chunk_w) or (seg // chunk_w) % n_prog)
               and chunk_w // 2 >= max(512, k8)):
            chunk_w //= 2
        if (seg // chunk_w) % n_prog:
            raise RuntimeError(f"segment={seg} cannot be split over {n_prog} NeuronCores")
        if not fits(128, chunk_w):
            raise RuntimeError(
                f"d={self.d} with storage_dtype={self._config.storage_dtype}, "
                f"segment={seg} and k={k8} does not fit in SBUF; use a smaller segment")
        q = _MAX_QUERY_BATCH
        while q > 128 and not fits(q, chunk_w):
            q -= 128
        return chunk_w, q

    def _search_batch(self, x, k, k8, chunk_w, bucket, kc):
        """Search up to `bucket` queries; returns (scores, ids, valid, m), where
        m is the largest kc-th best score of any chunk."""
        n, d = x.shape
        seg_size = self._config.segment
        alpha = 2.0 if self.metric_type == METRIC_L2 else 1.0
        q = np.zeros((bucket, d + 2), dtype="float32")
        q[:n, :d] = alpha * x
        q[:, d:] = 1.0
        q_t = np.ascontiguousarray(q.T.astype(self._dtype))

        res = self._res
        groups = self._launch_groups()

        def run(work):
            """Queue the kernels for these groups, then collect the results."""
            q_dev = {}
            launched = []
            for g in work:
                device = self._segments[g[0]].device
                if res.backend == "neuron":
                    db = self._dev_groups[g]
                    if device not in q_dev:
                        q_dev[device] = _to_torch(q_t).to(db.device)
                elif len(g) == 1:
                    db = self._segments[g[0]].host
                else:
                    db = np.hstack([self._segments[s].host for s in g])
                launched.append(res._launch(q_t, db, k8, chunk_w, seg_size, kc, q_dev.get(device)))
            out = []
            for g, l in zip(work, launched):
                for s, (v, i, m) in zip(g, res._finish(l, bucket, seg_size, len(g), k8)):
                    out.append((np.asarray(v, dtype="float32")[:n],
                                np.asarray(i).astype("int64")[:n] + s * seg_size,
                                np.asarray(m, dtype="float32")[:n]))
            return out

        # Kernel launches return without waiting, so each worker queues the
        # kernels on its NeuronCores first (one query upload per core), then
        # collects the results. A few workers keep a blocked launch on one core
        # from holding up the others; more workers only contend for the GIL.
        devices = sorted({seg.device for seg in self._segments})
        n_workers = min(len(devices), _SEARCH_WORKERS) if res.backend == "neuron" else 1
        # Worker w owns every n_workers-th core.
        work = [[g for g in groups
                 if devices.index(self._segments[g[0]].device) % n_workers == w]
                for w in range(n_workers)]
        if n_workers == 1:
            results = run(work[0])
        else:
            results = [r for rs in res._pool(n_workers).map(run, work) for r in rs]
        S, I, valid = _merge_candidates(np.hstack([r[0] for r in results]),
                                        np.hstack([r[1] for r in results]), k)
        return S, I, valid, np.max([r[2] for r in results], axis=0)

    def _launch_groups(self):
        """Segments searched by one kernel launch: up to segments_per_call
        segments of the same NeuronCore, in launch order (round-robin over the
        cores). For the neuron backend, also brings the device copies up to date."""
        by_device = {}
        for s, seg in enumerate(self._segments):
            by_device.setdefault(seg.device, []).append(s)
        per_call = self._config.segments_per_call
        if per_call is None:
            # Grouping saves host launches, which matters with many cores; on a
            # single core, one launch per segment overlaps better with the host.
            per_call = 4 if len(by_device) > 1 else 1
        per_call = 1 if self._res.backend == "emulate" else max(1, per_call)
        runs = [[tuple(segs[i:i + per_call]) for i in range(0, len(segs), per_call)]
                for segs in by_device.values()]
        groups = [g for rank in range(max(map(len, runs))) for r in runs if rank < len(r)
                  for g in [r[rank]]]
        if self._res.backend == "neuron":
            live = {}
            for g in groups:
                t = self._dev_groups.get(g)
                if t is None or any(self._segments[s].dirty for s in g):
                    t = None
                    self._dev_groups.pop(g, None)
                    host = self._segments[g[0]].host if len(g) == 1 else \
                        np.hstack([self._segments[s].host for s in g])
                    t = self._res._upload(host, self._segments[g[0]].device)
                live[g] = t
            for seg in self._segments:
                seg.dirty = False
            self._dev_groups = live
        return groups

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
        k8 = _div_ceil(k, 8) * 8
        if k8 > self._config.chunk_w:
            raise RuntimeError(f"k={k} is larger than chunk_w={self._config.chunk_w}")
        if self.ntotal > 0 and n > 0:
            chunk_w, q_max = self._kernel_shape(k8)
            # Results kept per chunk; fewer than k8 needs a recheck (see below).
            kc = self._config.chunk_candidates or k8
            n_c = self._config.segment // chunk_w // self._res.lnc
            if kc % 8 or kc >= k8 or n_c * kc < k8:
                kc = k8
            buckets = _query_buckets(q_max)
            for i0 in range(0, n, q_max):
                xb = x[i0:i0 + q_max]
                bucket = next(b for b in buckets if b >= len(xb))
                use_kc = kc
                if self._exact_batches > 0:
                    use_kc = k8
                    self._exact_batches -= 1
                S, Ires, valid, m = self._search_batch(xb, k, k8, chunk_w, bucket, use_kc)
                if use_kc < k8:
                    # A chunk kept only kc results. If its kc-th best is not
                    # below the k-th result, it may have held more of the top k:
                    # search those queries again keeping k8 per chunk.
                    redo = np.flatnonzero(m >= S[:, k - 1])
                    self.n_rechecked += len(redo)
                    if len(redo) > _RECHECK_LIMIT * len(xb):
                        # Data where chunks often hold many of the top k (e.g.
                        # near-duplicates stored together) would pay for two
                        # searches: keep k8 per chunk for a while, then retry.
                        self._exact_batches = _EXACT_BATCHES
                    if len(redo):
                        b2 = next(b for b in buckets if b >= len(redo))
                        S[redo], Ires[redo], valid[redo], _ = self._search_batch(
                            xb[redo], k, k8, chunk_w, b2, k8)
                if self.metric_type == METRIC_L2:
                    # |q|^2 of the rounded query that the kernel used.
                    qr = xb.astype(self._dtype).astype("float32")
                    Dres = np.maximum(np.einsum("ij,ij->i", qr, qr)[:, None] - S, 0)
                else:
                    Dres = S
                Dout[i0:i0 + len(xb)][valid] = Dres[valid]
                Iout[i0:i0 + len(xb)][valid] = Ires[valid]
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
        seg_size = self._config.segment
        out = np.empty((ni, self.d), dtype="float32")
        i = 0
        while i < ni:
            s, pos = divmod(n0 + i, seg_size)
            m = min(ni - i, seg_size - pos)
            out[i:i + m] = self._segments[s].host[:self.d, pos:pos + m].T
            i += m
        return out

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


def _merge_candidates(vals, ids, k):
    """Top k of per-segment candidates -> (scores, ids, valid)."""
    nq, M = vals.shape
    kk = min(k, M)
    top = np.argpartition(-vals, kk - 1, axis=1)[:, :kk]
    top_v = np.take_along_axis(vals, top, axis=1)
    order = np.argsort(-top_v, axis=1, kind="stable")
    S = np.take_along_axis(top_v, order, axis=1)
    I = np.take_along_axis(np.take_along_axis(ids, top, axis=1), order, axis=1)
    if kk < k:
        S = np.pad(S, ((0, 0), (0, k - kk)), constant_values=_PAD_BIAS)
        I = np.pad(I, ((0, 0), (0, k - kk)), constant_values=-1)
    return S, I, S > _INVALID_SCORE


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


def index_cpu_to_all_neurons(index, co=None, ncores=-1, provider=None):
    """Copy a CPU index to all NeuronCores, sharding the vectors over them
    (analog of index_cpu_to_all_gpus with sharding).

    ncores=-1 uses every logical NeuronCore torch-neuronx reports.
    """
    if ncores == -1:
        ncores = max(1, get_num_neuron_cores())
    index = downcast_index(index)
    if not isinstance(index, IndexFlat):
        raise RuntimeError(
            f"{type(index).__name__} is not implemented on Neuron "
            "(supported: IndexFlat, IndexFlatL2, IndexFlatIP)")
    config = NeuronIndexFlatConfig()
    config.devices = list(range(ncores))
    if co is not None:
        config.storage_dtype = co.storage_dtype
    res = provider if provider is not None else StandardNeuronResources()
    return NeuronIndexFlat(res, index, None, config)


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
