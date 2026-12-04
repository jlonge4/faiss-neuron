# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the Neuron backend (faiss/python/neuron_*.py).

The "emulate" backend (NumPy mirror of the NKI kernel) always runs. The
"simulate" backend (nki.simulate) runs when the nki package is installed, and is
required when FAISS_NEURON_REQUIRE_NKI=1 (set in CI).
"""

import os
import unittest

import numpy as np

import faiss
from common_faiss_tests import get_dataset_2
from faiss.neuron_emulate import flash_topk_emulated
from faiss.neuron_wrappers import _merge_candidates

try:
    import nki  # noqa: F401
    import nki.isa  # noqa: F401
    HAVE_NKI = True
except ImportError:
    HAVE_NKI = False
REQUIRE_NKI = os.environ.get("FAISS_NEURON_REQUIRE_NKI") == "1"


def recall(I, Iref):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(I, Iref)])


def small_config(storage_dtype="float32"):
    config = faiss.NeuronIndexFlatConfig()
    config.storage_dtype = storage_dtype
    config.chunk_w = 512
    config.block = 1024
    return config


class TestFlashTopkKernelAlgorithm(unittest.TestCase):
    """Chunked per-chunk top-k + host merge is exact (emulated kernel)."""

    def do_test(self, d, nq, nb, k, chunk_w):
        rs = np.random.RandomState(123)
        q_t = rs.randn(d, nq).astype("float32")
        db_t = rs.randn(d, nb).astype("float32")
        k8 = (k + 7) // 8 * 8
        vals, pos = flash_topk_emulated(q_t, db_t, k8=k8, chunk_w=chunk_w)
        S, I, _ = _merge_candidates(vals, pos, k, k8, chunk_w)
        scores = q_t.T @ db_t
        Iref = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        np.testing.assert_array_equal(I, Iref)
        np.testing.assert_allclose(
            S, np.take_along_axis(scores, Iref, axis=1), rtol=1e-5)

    def test_ragged_last_chunk(self):
        self.do_test(32, 4, 1000, 10, 512)

    def test_ragged_d_two_query_tiles(self):
        self.do_test(200, 130, 2500, 16, 512)

    def test_k_not_multiple_of_8(self):
        self.do_test(64, 7, 9000, 5, 4096)


class TestNeuronIndexFlat(unittest.TestCase):

    def do_test(self, metric, storage_dtype, nq=37, k=10):
        d, nb = 32, 3000
        _, xb, xq = get_dataset_2(d, 0, nb, nq)
        res = faiss.StandardNeuronResources("emulate")
        index = faiss.NeuronIndexFlat(res, d, metric, small_config(storage_dtype))
        index.add(xb[:1700])
        index.add(xb[1700:])  # crosses a capacity block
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

    def test_fewer_vectors_than_k(self):
        res = faiss.StandardNeuronResources("emulate")
        index = faiss.NeuronIndexFlatL2(res, 16, small_config())
        index.add(np.random.rand(5, 16).astype("float32"))
        D, I = index.search(np.random.rand(3, 16).astype("float32"), 8)
        self.assertTrue((I[:, :5] >= 0).all())
        self.assertTrue((I[:, 5:] == -1).all())
        self.assertTrue((D[:, 5:] == np.finfo("float32").max).all())

    def test_empty(self):
        res = faiss.StandardNeuronResources("emulate")
        index = faiss.NeuronIndexFlatIP(res, 8)
        D, I = index.search(np.zeros((2, 8), dtype="float32"), 3)
        self.assertTrue((I == -1).all())

    def test_add_with_ids_raises(self):
        res = faiss.StandardNeuronResources("emulate")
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

        res = faiss.StandardNeuronResources("emulate")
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
        res = faiss.StandardNeuronResources("emulate")
        with self.assertRaises(RuntimeError):
            faiss.index_cpu_to_neuron(res, 0, faiss.IndexHNSWFlat(8, 16))

    def test_knn_neuron(self):
        _, xb, xq = get_dataset_2(32, 0, 1000, 10)
        res = faiss.StandardNeuronResources("emulate")
        D, I = faiss.knn_neuron(res, xq, xb, 5)
        Dref, Iref = faiss.knn(xq, xb, 5)
        self.assertGreater(recall(I, Iref), 0.95)


@unittest.skipUnless(HAVE_NKI or REQUIRE_NKI, "nki not installed")
class TestNeuronSimulator(unittest.TestCase):
    """Runs the real NKI kernel in nki.simulate (CPU)."""

    def do_test(self, metric):
        d, nb, nq, k = 128, 9000, 32, 10
        _, xb, xq = get_dataset_2(d, 0, nb, nq)
        res = faiss.StandardNeuronResources("simulate")
        config = faiss.NeuronIndexFlatConfig()
        config.block = 4096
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


if __name__ == "__main__":
    unittest.main()
