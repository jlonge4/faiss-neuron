# faiss-neuron

A minimal, FAISS-compatible port of exact vector search to AWS Trainium, written in NKI.

```python
import faiss_neuron as fn

index = fn.IndexFlatIP(768)          # or fn.IndexFlatL2(768)
index.add(xb)                        # float32 numpy [n, d]
D, I = index.search(xq, k=10)        # float32 [nq, k], int64 [nq, k]  (same as faiss)

# drop-in from an existing faiss index
index = fn.index_cpu_to_neuron(faiss_cpu_index)
```

## Status

| Piece | State |
|---|---|
| `IndexFlatIP`, `IndexFlatL2` (add / search / reset / reconstruct) | done |
| `index_cpu_to_neuron`, `index_neuron_to_cpu` for `faiss.IndexFlat*` | done |
| Algorithm vs. exact search and faiss-cpu (NumPy emulation of the kernel) | passing, CI |
| NKI kernel in the `nki.simulate` CPU simulator (nki 0.8.0, trn2 target) | passing, CI |
| NKI kernel on trn2 hardware | **not yet run** |

The simulator executes kernels as Python and does not fully validate hardware constraints, so a
passing simulator run does not guarantee the kernel compiles with `neuronx-cc`.

## How it works

`flash_topk_kernel` (`src/faiss_neuron/kernels.py`) fuses scoring and selection so the
`[nq, N]` score matrix never touches HBM:

1. Queries (`[d, Q]`, transposed) are loaded into SBUF once.
2. The database is stored transposed (`[d, N]`) so every DMA row is long and contiguous.
   It is streamed in chunks of `chunk_w` vectors, and each chunk is reused by every query tile.
3. TensorE computes `scores[128 queries, 512]` per PSUM bank, accumulating over `d`.
4. VectorE runs `k8/8` rounds of `max8` + `nc_match_replace8` per chunk, giving the top
   `k8` scores and their positions for 128 queries in parallel.
5. Per-chunk candidates are merged into the final top-k on the host.

**Metrics with one matmul.** Each stored vector carries two extra bias rows and each query
a pair of ones:

| | query | vector | score |
|---|---|---|---|
| IP | `[q, 1, 1]` | `[x, 0, 0]` | `q·x` |
| L2 | `[2q, 1, 1]` | `[x, hi, lo]`, `hi+lo = -‖x‖²` | `2q·x - ‖x‖²` → `D = ‖q‖² - score` |
| unused capacity | | `[0, -1e30, 0]` | never selected |

The hi/lo split keeps `‖x‖²` accurate under bf16 storage. Capacity grows in fixed
blocks and query batches are padded to bucketed sizes, so the kernel compiles for a
handful of shapes.

**Why `max8` and not `nisa.topk`.** `nisa.topk` solves one problem per 16-partition group at
~4n GpSimd cycles. Here each query is a partition row, so `max8` serves 128 queries per
instruction at ~`chunk_w` VectorE cycles per pass. That is ~1/32 cycle per score for
k ≤ 16, in line with TensorE throughput at d ≈ 768.

## Backends

`backend=` on any index:

- `neuron`: `nki.execute` on a NeuronCore (picked automatically when `/dev/neuron0` exists)
- `simulate`: `nki.simulate` (CPU simulator; needs only the `nki` package, no Trainium)
- `emulate`: a pure NumPy mirror of the kernel (no Neuron dependencies; used by CI)

## Install

```bash
pip install -e ".[test]"
# for simulate / neuron backends:
pip install nki --extra-index-url https://pip.repos.neuron.amazonaws.com
pytest -q
python benchmarks/bench_flat.py --backend neuron --nb 1000000 --nq 1024 --d 768
```

## Roadmap

1. Compile with `neuronx-cc` and run on trn2. Profile it.
2. Perf: double-buffer DB chunks, batch candidate spills across chunks, and run the PSUM→SBUF
   copy on ScalarE so VectorE only does selection.
3. Shard the database across NeuronCores (local top-k → all-gather → merge), like `IndexShards`.
4. On-device final merge so search is a single kernel launch.
5. fp8 storage (`double_row` matmul) with bf16 rescoring of an oversampled candidate set.
6. `IndexIVFFlat`: centroid assignment with the same kernel, plus list scans grouped by probe.
7. `IndexRefine`-style hybrid: faiss-cpu IVF-PQ or HNSW candidates, exact rerank on Trainium.

Not planned: PQ/ADC and HNSW on device. They are lookup-table gathers and pointer chasing,
which don't map onto TensorE.
