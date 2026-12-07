# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Compare NeuronIndexFlat with the CPU IndexFlat: queries/s and recall@k.

    python benchs/bench_neuron_flat.py --nb 1000000 --nq 1024 --d 768 --backend neuron

Timings from the emulate and simulate backends measure correctness only.
"""

import argparse
import time

import numpy as np

import faiss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nb", type=int, default=200_000)
    p.add_argument("--nq", type=int, default=256)
    p.add_argument("--d", type=int, default=768)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--metric", choices=["L2", "IP"], default="IP")
    p.add_argument("--storage", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--backend", default="auto")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--segment", type=int, default=None, help="vectors per kernel call")
    p.add_argument("--no-cpu", action="store_true", help="skip the CPU baseline")
    p.add_argument("--ncores", type=int, default=1, help="NeuronCores to shard over (-1: all)")
    args = p.parse_args()

    rs = np.random.RandomState(0)
    xb = rs.randn(args.nb, args.d).astype("float32")
    xq = rs.randn(args.nq, args.d).astype("float32")
    if args.metric == "IP":
        faiss.normalize_L2(xb)
        faiss.normalize_L2(xq)
    metric = faiss.METRIC_L2 if args.metric == "L2" else faiss.METRIC_INNER_PRODUCT

    res = faiss.StandardNeuronResources(args.backend)
    config = faiss.NeuronIndexFlatConfig()
    config.storage_dtype = args.storage
    if args.segment:
        config.segment = args.segment
    if args.ncores != 1:
        n = faiss.get_num_neuron_cores() if args.ncores == -1 else args.ncores
        config.devices = list(range(n))
    index = faiss.NeuronIndexFlat(res, args.d, metric, config)
    index.add(xb)
    print(f"backend={res.getBackend()} nb={args.nb} nq={args.nq} d={args.d} "
          f"k={args.k} storage={args.storage} cores={len(index.getDevices())}")

    def timed(index):
        index.search(xq, args.k)  # warm up (and compile, on first use)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            _D, I = index.search(xq, args.k)
        return (time.perf_counter() - t0) / args.iters, I

    t0 = time.perf_counter()
    index.search(xq, args.k)
    print(f"first search (includes compile): {time.perf_counter() - t0:.1f} s")
    t, I = timed(index)
    print(f"Neuron: {args.nq / t:10.0f} QPS ({t * 1e3:.1f} ms/batch)")
    if args.no_cpu:
        return

    cpu = faiss.IndexFlat(args.d, metric)
    cpu.add(xb)
    t, Iref = timed(cpu)
    print(f"CPU:    {args.nq / t:10.0f} QPS ({t * 1e3:.1f} ms/batch, "
          f"{faiss.omp_get_max_threads()} threads)")
    rec = np.mean([len(set(a) & set(b)) / args.k for a, b in zip(I, Iref)])
    print(f"recall@{args.k} vs CPU: {rec:.4f}")


if __name__ == "__main__":
    main()
