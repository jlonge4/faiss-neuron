# Faiss for AWS Neuron

This is [Faiss](https://github.com/facebookresearch/faiss) with the GPU backends removed
and an exact-search backend for AWS Trainium and Inferentia added. The C++ library is the
upstream CPU build from the commit recorded in `UPSTREAM`.

```python
import faiss

res = faiss.StandardNeuronResources()          # backend: auto | neuron | simulate | emulate
index = faiss.NeuronIndexFlatL2(res, d)        # or NeuronIndexFlatIP
index.add(xb)
D, I = index.search(xq, k)

index = faiss.index_cpu_to_neuron(res, 0, cpu_index)   # IndexFlat / IndexFlatL2 / IndexFlatIP
cpu_index = faiss.index_neuron_to_cpu(index)
D, I = faiss.knn_neuron(res, xq, xb, k)
```

The names follow the GPU API they replace: `StandardGpuResources` → `StandardNeuronResources`,
`GpuIndexFlatL2` → `NeuronIndexFlatL2`, `index_cpu_to_gpu` → `index_cpu_to_neuron`,
`knn_gpu` → `knn_neuron`.

## How it works

The backend is Python plus one NKI kernel: `faiss/python/neuron_wrappers.py`,
`neuron_kernels.py` and `neuron_emulate.py`.

- The database is split into segments of 131,072 vectors, stored transposed (`[d, n]`) in
  bf16 (default) or fp32. Each segment is copied to device memory once and stays there. A
  search uploads only the queries.
- `flash_topk_kernel` runs once per segment. TensorE scores a 4096-vector chunk against up to
  128 queries in PSUM. VectorE keeps each chunk's top k with `max8` + `nc_match_replace8`,
  then reduces all chunks of the segment to the top k. The score matrix never reaches HBM.
  The host merges the per-segment results.
- L2 and IP use the same kernel. Each stored vector carries two extra rows (`-‖x‖²` as a bf16
  hi/lo pair for L2, `0` for IP, `-1e30` for unused slots) and each query a matching pair
  of ones.
- On a NeuronCore the segments are torch tensors on the `neuron` device (torch-neuronx), and
  the kernel is called with them directly. torch-neuronx compiles it once per shape and caches
  it. Query batches are padded to 16, 128, 256, 512 or 1024 to keep the shape count small.

## Backends

| backend | runs on | needs |
|---|---|---|
| `neuron` | a NeuronCore (`config.device`) | Trainium/Inferentia host, `nki`, `torch-neuronx` |
| `simulate` | NKI CPU simulator (`nki.simulate`) | `nki` |
| `emulate` | NumPy mirror of the kernel | nothing extra |

`auto` picks `neuron` when `/dev/neuron0` exists, `simulate` when only `nki` is installed,
and `emulate` otherwise.

## Performance

`benchs/bench_neuron_flat.py` on a trn2.3xlarge, one NeuronCore, bf16 storage, 1M vectors,
d=768, k=10. The CPU baseline is the `faiss-cpu` wheel on the same host's 12 vCPUs. Times
include copying queries in and results out, and the host merge.

| queries | metric | Neuron | CPU `IndexFlat` | recall@10 vs CPU |
|---|---|---|---|---|
| 128 | IP | 12,806 QPS (10.0 ms) | 33 QPS | 0.994 |
| 128 | L2 | 12,887 QPS (9.9 ms) | 33 QPS | 0.992 |
| 1024 | IP | 18,609 QPS (55.0 ms) | 112 QPS | 0.994 |
| 1024 | L2 | 18,386 QPS (55.7 ms) | 105 QPS | 0.993 |

Recall below 1 comes from bf16 rounding; with `storage_dtype = "float32"` the results match
`IndexFlat` exactly. The first search of a new shape compiles the kernel (about 10 s).

## Limitations

- Only flat (exact) indexes, L2 and inner product.
- Neuron indexes are Python objects, not C++ `faiss::Index` subclasses. They cannot be nested
  in C++ meta-indexes (`IndexIDMap`, `IndexShards`, `IndexRefine`) or serialized directly;
  convert with `index_neuron_to_cpu` first.
- One index uses one NeuronCore. Sharding across cores is not implemented yet.
- bf16 storage reorders near ties; use `config.storage_dtype = "float32"` for exact results.

## Build

```bash
cmake -B build -DFAISS_ENABLE_PYTHON=ON -DBUILD_TESTING=OFF .
make -C build -j swigfaiss
pip install build/faiss/python
# nki and torch-neuronx come with the Neuron SDK (Neuron DLAMI or Neuron PyTorch containers)
pytest tests/test_neuron.py                                   # emulated kernel
FAISS_NEURON_TEST_BACKEND=neuron pytest tests/test_neuron.py  # on a Neuron device
python benchs/bench_neuron_flat.py --backend neuron --nb 1000000 --nq 1024 --d 768
```

Build options and the CPU test suite are in [INSTALL.md](INSTALL.md).

## Upstream Faiss

Faiss is developed by Meta's [Fundamental AI Research](https://ai.facebook.com/) group. For
the CPU indexes see the [Faiss wiki](https://github.com/facebookresearch/faiss/wiki) and the
[API documentation](https://faiss.ai/). To cite Faiss:

```
@article{douze2024faiss,
      title={The Faiss library},
      author={Matthijs Douze and Alexandr Guzhva and Chengqi Deng and Jeff Johnson and Gergely Szilvasy and Pierre-Emmanuel Mazaré and Maria Lomeli and Lucas Hosseini and Hervé Jégou},
      year={2024},
      eprint={2401.08281},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```

Faiss is MIT-licensed, see [LICENSE](LICENSE). Copyright © Meta Platforms, Inc.
