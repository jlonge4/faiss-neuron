# faiss-neuron

Faiss with exact nearest-neighbor search on AWS Trainium and Inferentia.

```python
import faiss

res = faiss.StandardNeuronResources()
index = faiss.NeuronIndexFlatIP(res, d)        # or NeuronIndexFlatL2
index.add(xb)                                  # float32 [n, d]
D, I = index.search(xq, k)                     # float32 [nq, k], int64 [nq, k]

index = faiss.index_cpu_to_neuron(res, 0, cpu_index)   # from IndexFlat / IndexFlatL2 / IndexFlatIP
cpu_index = faiss.index_neuron_to_cpu(index)
D, I = faiss.knn_neuron(res, xq, xb, k)
```

All other Faiss indexes run on the CPU as usual.

## Performance

trn2.3xlarge, one logical NeuronCore (LNC=2, two physical cores), 1M vectors, d=768, k=10,
bf16 storage (`benchs/bench_neuron_flat.py`). The CPU baseline is `IndexFlatIP` on the same
host's 12 vCPUs.

| queries per batch | Neuron | CPU | recall@10 vs CPU |
|---|---|---|---|
| 128 | 26,524 QPS (4.8 ms) | 32 QPS | 0.994 |
| 1024 | 42,280 QPS (24.2 ms) | 112 QPS | 0.994 |

Times include copying queries in and results out. L2 runs at the same speed.

Accuracy against `IndexFlat`, same data, 1024 queries:

| storage | metric | identical result ids | max relative distance error |
|---|---|---|---|
| fp32 | IP | 100% | 4.8e-7 |
| fp32 | L2 | 99.99% (one exact distance tie) | 5.0e-7 |
| bf16 | IP | 94.1% (recall@10 0.994) | 2.2e-3 |
| bf16 | L2 | 93.0% (recall@10 0.993) | 6.5e-4 |

With bf16, results differ only where neighbors are within bf16 precision of each other.

### Multiple NeuronCores

`faiss.index_cpu_to_all_neurons(index)` spreads the database segments over all logical
NeuronCores (or `ncores=N` of them). Each core searches its own segments and the host merges
the results; ids match the single-core run exactly. trn2.48xlarge, d=768, k=10, bf16, IP:

| vectors | cores | 128 queries | 1024 queries |
|---|---|---|---|
| 1M | 1 | 27,574 QPS | 45,762 QPS |
| 1M | 4 | 57,201 QPS | 112,080 QPS |
| 16M | 1 | 2,589 QPS* | 3,259 QPS* |
| 16M | 4 | 6,448 QPS | 10,785 QPS |
| 16M | 16 | 13,284 QPS | 25,576 QPS |
| 16M | 64 | 6,367 QPS | 29,133 QPS |

\* measured with `segments_per_call = 1`.

One kernel launch scans up to `config.segments_per_call` (default 4) segments of a core.
Four host threads drive the cores (`FAISS_NEURON_SEARCH_WORKERS`); each queues its
launches, then collects the results. With 64 cores at 16M vectors each core holds one
segment, so per-core host work (query upload, launch, readback) limits throughput.

## How it works

- `add()` stores the vectors in segments of 262,144 and copies each segment to device memory
  once. `search()` sends only the queries.
- One NKI kernel (`faiss/python/neuron_kernels.py`) runs per segment. Under LNC=2 it runs on
  both physical cores, each scanning half of the segment. Database chunks and score tiles are
  double buffered, so loading, scoring and selection overlap. The TensorEngine computes
  query-vector scores in PSUM. The VectorEngine keeps the top k per query with `max8` and
  `nc_match_replace8`, first per 4096-vector chunk and then across the segment. Scores never
  leave the chip; each segment returns k results per query, and the host merges segments.
- L2 and inner product use the same kernel: each stored vector has two extra rows holding
  `-‖x‖²` (L2) or 0 (IP), and each query has two matching ones.
- The kernel is compiled on the first search of each shape (10 to 30 s) and cached by
  torch-neuronx. Query batches are padded to 16, 128, 256, 512 or 1024 rows.

## Configuration

`NeuronIndexFlatConfig`:

| field | default | meaning |
|---|---|---|
| `device` | 0 | logical NeuronCore index |
| `storage_dtype` | `"bfloat16"` | `"bfloat16"` or `"float32"` |
| `segment` | 262144 | vectors per kernel call. Larger means fewer calls per search, longer compiles and fewer queries per call (SBUF limit). On trn2, 262,144 was fastest at 128 queries and tied at 1024, compared with 65,536, 131,072 and 524,288. |
| `chunk_w` | 4096 | vectors per selection step, multiple of 512. Halved automatically when it does not fit in SBUF (fp32 at d=768 uses 2048). |

`StandardNeuronResources(backend)` picks where the kernel runs:

| backend | runs on | needs |
|---|---|---|
| `neuron` | a NeuronCore | Trainium/Inferentia host with `nki` and `torch-neuronx` |
| `simulate` | the NKI CPU simulator | `nki` |
| `emulate` | NumPy | nothing extra |

The default, `auto`, picks the first one available.

## Limitations

- Exact search only (`IndexFlatL2`, `IndexFlatIP`).
- Neuron indexes are Python objects. To nest one in `IndexIDMap` or `IndexShards`, or to save
  it, convert it with `index_neuron_to_cpu` first.
- One index uses one logical NeuronCore.

## Build and test

```bash
cmake -B build -DFAISS_ENABLE_PYTHON=ON -DBUILD_TESTING=OFF .
make -C build -j swigfaiss
pip install build/faiss/python
pytest tests/test_neuron.py                                   # NumPy emulation of the kernel
FAISS_NEURON_TEST_BACKEND=neuron pytest tests/test_neuron.py  # on a Neuron device
python benchs/bench_neuron_flat.py --backend neuron --nb 1000000 --nq 1024 --d 768
```

The Neuron SDK images (Neuron DLAMI, Neuron PyTorch containers) include `nki` and
`torch-neuronx`. More build options are in [INSTALL.md](INSTALL.md).

## License

Based on [Faiss](https://github.com/facebookresearch/faiss) at the commit in `UPSTREAM`. MIT
license, see [LICENSE](LICENSE). Copyright © Meta Platforms, Inc. To cite Faiss:
[The Faiss library](https://arxiv.org/abs/2401.08281) (Douze et al., 2024).
