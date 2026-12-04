"""
Compare faiss_neuron.IndexFlat against faiss-cpu IndexFlat: recall@k and queries/sec.

    python benchmarks/bench_flat.py --nb 1000000 --nq 1024 --d 768 --k 10 --backend neuron

Numbers from --backend emulate or simulate measure correctness only, not speed.
"""

import argparse
import time

import numpy as np

import faiss_neuron as fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nb", type=int, default=200_000)
    p.add_argument("--nq", type=int, default=256)
    p.add_argument("--d", type=int, default=768)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--metric", choices=["ip", "l2"], default="ip")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--backend", default="auto")
    p.add_argument("--iters", type=int, default=5)
    a = p.parse_args()

    rng = np.random.default_rng(0)
    xb = rng.standard_normal((a.nb, a.d)).astype(np.float32)
    xq = rng.standard_normal((a.nq, a.d)).astype(np.float32)
    if a.metric == "ip":
        xb /= np.linalg.norm(xb, axis=1, keepdims=True)
        xq /= np.linalg.norm(xq, axis=1, keepdims=True)

    metric = fn.METRIC_INNER_PRODUCT if a.metric == "ip" else fn.METRIC_L2
    neu = fn.IndexFlat(a.d, metric=metric, backend=a.backend, dtype=a.dtype)
    neu.add(xb)
    print(f"backend={neu.backend} nb={a.nb} nq={a.nq} d={a.d} k={a.k} dtype={a.dtype}")

    neu.search(xq, a.k)  # warmup / compile
    t0 = time.perf_counter()
    for _ in range(a.iters):
        D, I = neu.search(xq, a.k)
    t_neu = (time.perf_counter() - t0) / a.iters
    print(f"faiss-neuron: {a.nq / t_neu:,.0f} QPS ({t_neu * 1e3:.1f} ms/batch)")

    try:
        import faiss
    except ImportError:
        print("faiss not installed; skipping CPU comparison")
        return
    cpu = faiss.IndexFlatIP(a.d) if a.metric == "ip" else faiss.IndexFlatL2(a.d)
    cpu.add(xb)
    t0 = time.perf_counter()
    D_ref, I_ref = cpu.search(xq, a.k)
    t_cpu = time.perf_counter() - t0
    rec = np.mean([len(set(x) & set(y)) / a.k for x, y in zip(I, I_ref)])
    print(f"faiss-cpu:    {a.nq / t_cpu:,.0f} QPS ({t_cpu * 1e3:.1f} ms/batch)")
    print(f"recall@{a.k} vs faiss-cpu: {rec:.4f}")


if __name__ == "__main__":
    main()
