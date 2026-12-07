# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the Neuron backend (faiss/python/neuron_*.py).

The index and cloner tests run on FAISS_NEURON_TEST_BACKEND (default
"emulate", the NumPy mirror of the NKI kernel; set it to "neuron" on a
Trainium/Inferentia host). TestNeuronSimulator runs the kernel in nki.simulate
when nki is installed, and is required when FAISS_NEURON_REQUIRE_NKI=1 (CI).
"""

import os
import unittest

import numpy as np

import faiss
from common_faiss_tests import get_dataset_2
from faiss.neuron_emulate import flash_topk_emulated

try:
    import nki  # noqa: F401
    import nki.isa  # noqa: F401
    HAVE_NKI = True
except ImportError:
    HAVE_NKI = False
REQUIRE_NKI = os.environ.get("FAISS_NEURON_REQUIRE_NKI") == "1"
BACKEND = os.environ.get("FAISS_NEURON_TEST_BACKEND", "emulate")


def recall(I, Iref):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(I, Iref)])


def small_config(storage_dtype="float32"):
    config = faiss.NeuronIndexFlatConfig()
    config.storage_dtype = storage_dtype
    config.chunk_w = 512
    config.segment = 1024
    return config


def run_recheck(tc, backend):
    # Every query's top 16 lies in one chunk, so keeping 8 results per
    # chunk misses some: the recheck must restore the exact result.
    d, nb, nq, k = 32, 4096, 20, 16
    rs = np.random.RandomState(7)
    xq = rs.randn(nq, d).astype("float32")
    xb = rs.randn(nb, d).astype("float32") * 10
    xb[512:512 + nq * k] = np.repeat(xq, k, axis=0) + rs.randn(nq * k, d).astype("float32") * 0.1
    res = faiss.StandardNeuronResources(backend)
    config = small_config()
    config.segment = 4096
    index = faiss.NeuronIndexFlatL2(res, d, config)
    index.add(xb)
    ref = faiss.IndexFlatL2(d)
    ref.add(xb)
    Dref, Iref = ref.search(xq, k)
    D, I = index.search(xq, k)
    tc.assertGreater(index.n_rechecked, 0)
    np.testing.assert_array_equal(I, Iref)
    np.testing.assert_allclose(D, Dref, rtol=1e-4, atol=1e-3)
    # Most queries needed the recheck, so the next searches skip the reduced
    # per-chunk selection (no second pass) and stay exact.
    n0 = index.n_rechecked
    tc.assertGreater(index._exact_batches, 0)
    np.testing.assert_array_equal(index.search(xq, k)[1], Iref)
    tc.assertEqual(index.n_rechecked, n0)


class TestFlashTopkKernelAlgorithm(unittest.TestCase):
    """Per-chunk top-k plus the in-kernel merge is exact (emulated kernel)."""

    def do_test(self, d, nq, S, k8, chunk_w, kc=0):
        rs = np.random.RandomState(123)
        q_t = rs.randn(d, nq).astype("float32")
        db_t = rs.randn(d, S).astype("float32")
        vals, ids = flash_topk_emulated(q_t, db_t, k8=k8, chunk_w=chunk_w, kc=kc)
        scores = q_t.T @ db_t
        Iref = np.argsort(-scores, axis=1, kind="stable")[:, :k8]
        # Column k8 is the largest kc-th best score over the chunks.
        kc = kc or k8
        per_chunk = -np.sort(-scores.reshape(nq, S // chunk_w, chunk_w), axis=2)
        np.testing.assert_allclose(vals[:, k8], per_chunk[:, :, kc - 1].max(1), rtol=1e-5)
        # With kc < k8, rows whose k8-th result beats every chunk's kc-th best
        # are exact; with kc == k8 all rows are.
        exact = vals[:, k8] < vals[:, k8 - 1] if kc < k8 else np.ones(nq, bool)
        np.testing.assert_array_equal(ids[exact].astype("int64"), Iref[exact])
        np.testing.assert_allclose(
            vals[exact, :k8], np.take_along_axis(scores, Iref, axis=1)[exact], rtol=1e-5)

    def test_one_chunk(self):
        self.do_test(32, 4, 512, 8, 512)

    def test_two_query_tiles_many_chunks(self):
        self.do_test(200, 130, 2560, 16, 512)

    def test_k8_not_power_of_2(self):
        self.do_test(64, 7, 8192, 24, 4096)

    def test_fewer_per_chunk(self):
        self.do_test(32, 50, 8192, 16, 512, kc=8)


class TestNeuronIndexFlat(unittest.TestCase):

    def do_test(self, metric, storage_dtype, nq=37, k=10):
        d, nb = 32, 3000
        _, xb, xq = get_dataset_2(d, 0, nb, nq)
        res = faiss.StandardNeuronResources(BACKEND)
        index = faiss.NeuronIndexFlat(res, d, metric, small_config(storage_dtype))
        index.add(xb[:1700])
        index.add(xb[1700:])  # fills a segment and starts new ones
        self.assertEqual(index.ntotal, nb)
        D, I = index.search(xq, k)

        ref = faiss.IndexFlat(d, metric)
        ref.add(xb)
        Dref, Iref = ref.search(xq, k)
        if storage_dtype == "float32":
            np.testing.assert_array_equal(I, Iref)
            np.testing.assert_allclose(D, Dref, rtol=1e-4, atol=1e-3)
        else:
            self.assertGreater(recall(I, Iref), 0.95)
            if metric == faiss.METRIC_L2:
                # Distances are exact for the stored (rounded) vectors.
                xr = index.reconstruct_n(0, nb)
                qr = xq.astype(index._dtype).astype("float32")
                Dstored = ((qr[:, None, :] - xr[I]) ** 2).sum(-1)
                np.testing.assert_allclose(D, Dstored, rtol=1e-3, atol=1e-2)

    def test_L2_fp32(self):
        self.do_test(faiss.METRIC_L2, "float32")

    def test_IP_fp32(self):
        self.do_test(faiss.METRIC_INNER_PRODUCT, "float32")

    def test_L2_bf16(self):
        self.do_test(faiss.METRIC_L2, "bfloat16")

    def test_IP_bf16(self):
        self.do_test(faiss.METRIC_INNER_PRODUCT, "bfloat16")

    def test_nq_over_128(self):
        self.do_test(faiss.METRIC_L2, "float32", nq=200)

    def test_add_after_search(self):
        # Adding to a searched index changes which segments share a kernel launch.
        d, nb = 32, 3000
        _, xb, xq = get_dataset_2(d, 0, nb, 20)
        res = faiss.StandardNeuronResources(BACKEND)
        config = small_config()
        config.segments_per_call = 2
        index = faiss.NeuronIndexFlatL2(res, d, config)
        ref = faiss.IndexFlatL2(d)
        for i0, i1 in [(0, 1500), (1500, 2100), (2100, nb)]:
            index.add(xb[i0:i1])
            ref.add(xb[i0:i1])
            np.testing.assert_array_equal(index.search(xq, 10)[1], ref.search(xq, 10)[1])

    def test_recheck(self):
        run_recheck(self, BACKEND)

    def test_fewer_vectors_than_k(self):
        res = faiss.StandardNeuronResources(BACKEND)
        index = faiss.NeuronIndexFlatL2(res, 16, small_config())
        index.add(np.random.rand(5, 16).astype("float32"))
        D, I = index.search(np.random.rand(3, 16).astype("float32"), 8)
        self.assertTrue((I[:, :5] >= 0).all())
        self.assertTrue((I[:, 5:] == -1).all())
        self.assertTrue((D[:, 5:] == np.finfo("float32").max).all())

    def test_empty(self):
        res = faiss.StandardNeuronResources(BACKEND)
        index = faiss.NeuronIndexFlatIP(res, 8)
        D, I = index.search(np.zeros((2, 8), dtype="float32"), 3)
        self.assertTrue((I == -1).all())

    def test_add_with_ids_raises(self):
        res = faiss.StandardNeuronResources(BACKEND)
        index = faiss.NeuronIndexFlatL2(res, 8)
        with self.assertRaises(RuntimeError):
            index.add_with_ids(np.zeros((1, 8), "float32"), np.zeros(1, "int64"))


class TestNeuronCloner(unittest.TestCase):

    def do_test(self, metric):
        d, nb, nq, k = 32, 2000, 20, 7
        _, xb, xq = get_dataset_2(d, 0, nb, nq)
        cpu = faiss.IndexFlat(d, metric)
        cpu.add(xb)
        Dref, Iref = cpu.search(xq, k)

        res = faiss.StandardNeuronResources(BACKEND)
        co = faiss.NeuronClonerOptions()
        co.storage_dtype = "float32"
        neu = faiss.index_cpu_to_neuron(res, 0, cpu, co)
        self.assertEqual(neu.metric_type, metric)
        D, I = neu.search(xq, k)
        np.testing.assert_array_equal(I, Iref)

        back = faiss.index_neuron_to_cpu(neu)
        self.assertEqual(back.ntotal, nb)
        np.testing.assert_array_equal(back.search(xq, k)[1], Iref)

    def test_L2(self):
        self.do_test(faiss.METRIC_L2)

    def test_IP(self):
        self.do_test(faiss.METRIC_INNER_PRODUCT)

    def test_unsupported_index(self):
        res = faiss.StandardNeuronResources(BACKEND)
        with self.assertRaises(RuntimeError):
            faiss.index_cpu_to_neuron(res, 0, faiss.IndexHNSWFlat(8, 16))

    def test_sharded(self):
        # Segments spread over several NeuronCores give the same results as one.
        _, xb, xq = get_dataset_2(32, 0, 3000, 20)
        res = faiss.StandardNeuronResources(BACKEND)
        ncores = max(2, faiss.get_num_neuron_cores()) if BACKEND == "neuron" else 3
        config = small_config()
        config.devices = list(range(ncores))
        index = faiss.NeuronIndexFlatL2(res, 32, config)
        index.add(xb)
        self.assertEqual(len({s.device for s in index._segments}), min(ncores, 3))
        ref = faiss.IndexFlatL2(32)
        ref.add(xb)
        np.testing.assert_array_equal(index.search(xq, 10)[1], ref.search(xq, 10)[1])

    def test_knn_neuron(self):
        _, xb, xq = get_dataset_2(32, 0, 1000, 10)
        res = faiss.StandardNeuronResources(BACKEND)
        D, I = faiss.knn_neuron(res, xq, xb, 5)
        Dref, Iref = faiss.knn(xq, xb, 5)
        self.assertGreater(recall(I, Iref), 0.95)


@unittest.skipUnless(HAVE_NKI or REQUIRE_NKI, "nki not installed")
class TestNeuronSimulator(unittest.TestCase):
    """Runs the real NKI kernel in nki.simulate (CPU). Three 4096-vector segments."""

    def do_test(self, metric):
        d, nb, nq, k = 128, 9000, 32, 10
        _, xb, xq = get_dataset_2(d, 0, nb, nq)
        res = faiss.StandardNeuronResources("simulate")
        config = faiss.NeuronIndexFlatConfig()
        config.segment = 4096
        config.segments_per_call = 4   # one launch scans all three segments
        index = faiss.NeuronIndexFlat(res, d, metric, config)
        index.add(xb)
        D, I = index.search(xq, k)
        ref = faiss.IndexFlat(d, metric)
        ref.add(xb)
        self.assertGreater(recall(I, ref.search(xq, k)[1]), 0.95)

    def test_L2(self):
        self.do_test(faiss.METRIC_L2)

    def test_IP(self):
        self.do_test(faiss.METRIC_INNER_PRODUCT)

    def test_recheck(self):
        run_recheck(self, "simulate")


if __name__ == "__main__":
    unittest.main()
