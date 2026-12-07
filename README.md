# faiss-neuron

Faiss with flat and IVF-Flat nearest-neighbor search on AWS Trainium and Inferentia.

```python
import faiss

res = faiss.StandardNeuronResources()
index = faiss.NeuronIndexFlatIP(res, d)        # or NeuronIndexFlatL2
index.add(xb)                                  # float32 [n, d]
D, I = index.search(xq, k)                     # float32 [nq, k], int64 [nq, k]

index = faiss.NeuronIndexIVFFlat(res, d, nlist)      # k-means on the NeuronCore
index.train(xt)
index.add(xb)
index.nprobe = 16

index = faiss.index_cpu_to_neuron(res, 0, cpu_index)   # from IndexFlat* or IndexIVFFlat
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
| 128 | 33,161 QPS (3.9 ms) | 32 QPS | 0.994 |
| 1024 | 59,953 QPS (17.1 ms) | 112 QPS | 0.994 |

Times include copying queries in and results out. L2 runs at the same speed. At k=32 a
1024-query batch takes 20.4 ms.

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

Measured before `chunk_candidates` (below), which makes k=10 batches of 1024 queries about
1.35x faster per core. \* measured with `segments_per_call = 1`.

When an index spans several cores, one kernel launch scans up to 4 segments of a core
(`config.segments_per_call`).
Four host threads drive the cores (`FAISS_NEURON_SEARCH_WORKERS`); each queues its
launches, then collects the results. With 64 cores at 16M vectors each core holds one
segment, so per-core host work (query upload, launch, readback) limits throughput.

### IVF-Flat

trn2.3xlarge, one logical NeuronCore, 1M vectors, d=768, nlist=1024, k=10, bf16 storage,
time per batch. CPU is `IndexIVFFlat` on the same host's 12 vCPUs.

| queries | Neuron flat | Neuron IVF nprobe=16 | CPU IVF nprobe=16 | Neuron IVF nprobe=64 | CPU IVF nprobe=64 |
|---|---|---|---|---|---|
| 1 | 3.6 ms | 2.5 ms | 7.7 ms | 3.5 ms | 32 ms |
| 128 | 3.9 ms | 13 ms | 176 ms | 15 ms | 720 ms |
| 1000 | 17 ms | 22 ms | 1,344 ms | 49 ms | 5,365 ms |

At 1M vectors the flat index is faster than IVF-Flat on Neuron; IVF-Flat is for indexes too
large to scan per query. With float32 storage, results equal `IndexIVFFlat.search_preassigned`
with the same probes (max relative distance error 5e-7). `train()` runs k-means with
`faiss.Clustering` defaults; on this data it took 125 s (CPU: 20 s).

With batches, most probed blocks are probed by only a few queries, so most of the
database is read for few queries; the slots then cost more than the flat scan.

## How it works

- `add()` stores the vectors in segments of 262,144 and copies each segment to device memory
  once. `search()` sends only the queries.
- One NKI kernel (`faiss/python/neuron_kernels.py`) runs per segment. Under LNC=2 it runs on
  both physical cores, each scanning half of the segment. Database chunks and score tiles are
  double buffered, so loading, scoring and selection overlap. The TensorEngine computes
  query-vector scores in PSUM. The VectorEngine keeps the top 8 per query of each
  4096-vector chunk with `max8` and `nc_match_replace8`, then the top k across the segment.
  Scores never leave the chip; each segment returns k results per query, and the host merges
  segments.
- Keeping 8 per chunk is exact unless one chunk holds more than 8 of a query's top k. The
  kernel also returns each query's largest 8th-best chunk score; when it is not below the
  k-th result, the host searches that query again keeping k per chunk. If more than 10% of a
  batch needs this (for example near-duplicates stored next to each other), the next 64
  batches keep k per chunk directly.
- L2 and inner product use the same kernel: each stored vector has two extra rows holding
  `-‖x‖²` (L2) or 0 (IP), and each query has two matching ones.
- IVF-Flat stores each inverted list in blocks of 512 vectors, partition-major, so a block
  loads with two contiguous DMAs. A search finds each query's nprobe nearest centroids with
  the flat kernel, then `ivf_scan_kernel` runs slots that each pair a segment of a list (up
  to 4 blocks, chosen per index from the list sizes) with up to 128 of the queries probing
  it, and select the top k over the whole segment. The blocks and query rows are read on the
  device (slot tables loaded once per launch), so one compiled kernel serves every batch.
  The host merges the top k.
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
| `chunk_candidates` | 8 | results kept per chunk before the segment-wide selection. 0 keeps k (one pass, no recheck). |
| `devices` | None | logical NeuronCores to spread segments over; overrides `device` |
| `segments_per_call` | None | segments of one core per kernel launch; None means 4 when `devices` has several cores, else 1 |

`NeuronIndexIVFFlatConfig` adds:

| field | default | meaning |
|---|---|---|
| `quantizer_storage_dtype` | `"float32"` | storage of the coarse centroids |
| `slots_per_call` | 512 | list segments scanned per kernel launch (even); launches of 8 to 256 slots pack the rest |

`StandardNeuronResources(backend)` picks where the kernel runs:

| backend | runs on | needs |
|---|---|---|
| `neuron` | a NeuronCore | Trainium/Inferentia host with `nki` and `torch-neuronx` |
| `simulate` | the NKI CPU simulator | `nki` |
| `emulate` | NumPy | nothing extra |

The default, `auto`, picks the first one available.

## Limitations

- Supported indexes: `IndexFlatL2`, `IndexFlatIP` and `IndexIVFFlat` (one NeuronCore).
- IVF-Flat copies all lists to the device again after each `add()` that precedes a search.
- Neuron indexes are Python objects. To nest one in `IndexIDMap` or `IndexShards`, or to save
  it, convert it with `index_neuron_to_cpu` first.
- fp32 storage at d=768 with the default segment supports k=32 but not k=100; larger k needs a
  smaller `segment`.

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
