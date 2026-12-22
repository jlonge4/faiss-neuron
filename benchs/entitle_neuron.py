# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Level-1 hardware entitlement, static kernel lint, and NKI simulator instruction
counts for the Faiss Neuron search kernels (after the usmith-neuron methodology).

    python benchs/entitle_neuron.py              # entitlement tables + static lint
    python benchs/entitle_neuron.py --counts     # also record nki.simulate op/DMA counts
"""

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Transfer:
    name: str
    bytes_each: float
    count: float = 1.0
    direction: str = "load"
    per_physical_core: bool = False

    def total(self, lnc: int = 1) -> float:
        return self.bytes_each * self.count * (lnc if self.per_physical_core else 1)


@dataclass
class OpCost:
    name: str
    flops: float
    transfers: list = field(default_factory=list)
    dtype: str = "bf16"

    def q_bytes(self, lnc: int = 1) -> float:
        return sum(t.total(lnc) for t in self.transfers)

    def intensity(self, lnc: int = 1) -> float:
        q = self.q_bytes(lnc)
        return float("inf") if q == 0 else self.flops / q


# Trainium2 logical-core roofs (from usmith-neuron hw.py / methodology/hw/trn2.md).
# BW is the weakest spec figure; replace with copy-kernel measurement on target host.
TRN2_ROOFS = {
    "trn2-lnc2": {"lnc": 2, "p_bf16": 158e12, "p_fp32": 40e12, "bw": 716e9, "bw_allcore": 622e9},
    "trn2-lnc1": {"lnc": 1, "p_bf16": 78.6e12, "p_fp32": 20e12, "bw": 375e9, "bw_allcore": 311e9},
}


def entitle_flash_topk(d=768, Q=1024, S=262144, k8=16, itemsize=2, lnc=2, metric_rows=0):
    """Level-1 W/Q model for one segment of flash_topk_kernel."""
    ds = d + metric_rows
    flops = 2.0 * Q * ds * S
    tr = [
        Transfer("q_t", ds * Q * itemsize, per_physical_core=True),
        Transfer("db_t", ds * S * itemsize),
        Transfer("out_vals", lnc * Q * (k8 + 1) * 4, direction="store"),
        Transfer("out_ids", lnc * Q * k8 * 4, direction="store"),
    ]
    return OpCost(f"flash_topk(Q={Q}, d={ds})", flops, tr, "fp32" if itemsize == 4 else "bf16")


def entitle_ivf_scan(d=770, n_slots=512, n_b=2, k8=16, itemsize=2, lnc=2):
    """Level-1 W/Q model for one launch of ivf_scan_kernel."""
    W = 512
    WB = n_b * W
    n_k = (d + 127) // 128
    q_cols = n_k * 128 if itemsize == 2 else d
    flops = 2.0 * n_slots * 128 * d * WB
    tr = [
        Transfer("q (dma_transpose)" if itemsize == 2 else "q (gather)", 128 * q_cols * itemsize, n_slots),
        Transfer("db_seg (main+tail)", d * WB * itemsize, n_slots),
        Transfer("slot tables", (128 + 1) * 4, n_slots),
        Transfer("out_vals+ids", 128 * k8 * 8, n_slots, direction="store"),
    ]
    return OpCost(f"ivf_scan(slots={n_slots}, n_b={n_b}, d={d})", flops, tr,
                  "fp32" if itemsize == 4 else "bf16")


def print_entitlement(op: OpCost, hw_name: str = "trn2-lnc2", measured_ms: float | None = None):
    hw = TRN2_ROOFS[hw_name]
    lnc = hw["lnc"]
    peak = hw["p_fp32"] if op.dtype == "fp32" else hw["p_bf16"]
    bw = hw["bw"]
    q_b = op.q_bytes(lnc)
    i_val = op.intensity(lnc)
    ridge = peak / bw
    t_te = op.flops / peak * 1e3
    t_hbm = q_b / bw * 1e3
    t_hbm_ac = q_b / hw["bw_allcore"] * 1e3
    t_best = max(t_te, t_hbm)
    t_worst = t_te + t_hbm
    bound = "TE-compute" if t_te >= t_hbm else "HBM-memory"
    print(f"== {op.name} on {hw_name} ({op.dtype}) ==")
    print(f"  W={op.flops / 1e9:.2f} GFLOP, Q={q_b / 1e6:.2f} MB, I={i_val:.1f} FLOP/B (ridge={ridge:.0f}, {bound})")
    print(f"  T_te={t_te:.3f} ms, T_hbm={t_hbm:.3f}..{t_hbm_ac:.3f} ms, T_best={t_best:.3f} ms, T_worst={t_worst:.3f} ms")
    if measured_ms is not None:
        print(f"  README baseline={measured_ms:.3f} ms ({measured_ms / t_best:.2f}x over T_best)")


def lint_kernels(path: Path) -> list[str]:
    """Static checks matching usmith-neuron isa_lint + hbm_lint rules."""
    src = path.read_text()
    lines = src.splitlines()
    tree = ast.parse(src, filename=str(path))
    errs = []

    def _attr(node):
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Name):
            return node.id
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "shared_hbm":
            if "hbm-lint: allowed" not in lines[node.lineno - 1]:
                errs.append(f"{path}:{node.lineno}: unguarded nl.shared_hbm (unsafe under LNC=1 HBM pairs)")
        if not isinstance(node, ast.Call):
            continue
        fn = _attr(node.func)
        span = lines[node.lineno - 1:(node.end_lineno or node.lineno)]
        if any("isa-lint: allowed" in ln for ln in span):
            continue
        if fn == "nc_matmul":
            dst = next((kw.value for kw in node.keywords if kw.arg == "dst"), node.args[0] if node.args else None)
            sliced = isinstance(dst, ast.Subscript) or (isinstance(dst, ast.Call) and _attr(dst.func) == "ap")
            if sliced and not any(kw.arg == "accumulate" for kw in node.keywords):
                errs.append(f"{path}:{node.lineno}: nc_matmul into PSUM slice without explicit accumulate=")
        elif fn == "tensor_tensor":
            op = next((kw.value for kw in node.keywords if kw.arg == "op"), node.args[3] if len(node.args) > 3 else None)
            if _attr(op) == "divide":
                errs.append(f"{path}:{node.lineno}: tensor_tensor op=divide is integer-only on device")
    return errs


def record_nki_counts(fn, *args, **kwargs):
    """Run an NKI kernel in nki.simulate and count issued NKI ISA ops and DMA bytes."""
    import nki
    import nki.isa as nisa

    ops = Counter()
    dma_bytes = 0
    saved = {}
    skip = ("_", "get_", "register_", "nc_version", "dge_mode", "engine", "oob_mode", "matmul_perf_mode")
    for name in dir(nisa):
        orig = getattr(nisa, name)
        if name.startswith(skip) or isinstance(orig, type) or not callable(orig):
            continue
        saved[name] = orig

        def make_wrap(op_name, orig_fn):
            def wrapped(*a, **kw):
                nonlocal dma_bytes
                ops[op_name] += 1
                if op_name in ("dma_copy", "dma_transpose"):
                    dst = kw.get("dst", a[0] if a else None)
                    sh = getattr(dst, "shape", None)
                    if sh is not None:
                        sz = np.dtype(getattr(dst, "dtype", np.float32)).itemsize
                        dma_bytes += int(np.prod(sh)) * sz
                return orig_fn(*a, **kw)
            return wrapped

        setattr(nisa, name, make_wrap(name, orig))
    try:
        nki.simulate(fn)(*args, **kwargs)
    finally:
        for name, orig in saved.items():
            setattr(nisa, name, orig)
    return ops, dma_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--hw", choices=sorted(TRN2_ROOFS), default="trn2-lnc2")
    p.add_argument("--counts", action="store_true", help="run nki.simulate instruction/DMA counts")
    args = p.parse_args()

    lnc = TRN2_ROOFS[args.hw]["lnc"]
    print_entitlement(entitle_flash_topk(d=768, Q=128, S=262144, lnc=lnc, metric_rows=0), args.hw,
                      measured_ms=3.9 / 4 if lnc == 2 else None)
    print_entitlement(entitle_flash_topk(d=768, Q=1024, S=262144, lnc=lnc, metric_rows=0), args.hw,
                      measured_ms=17.1 / 4 if lnc == 2 else None)
    print_entitlement(entitle_flash_topk(d=768, Q=1024, S=262144, lnc=lnc, metric_rows=2), args.hw)
    print_entitlement(entitle_ivf_scan(d=770, n_slots=512, n_b=2, lnc=lnc), args.hw)

    kpath = Path(__file__).resolve().parents[1] / "faiss" / "python" / "neuron_kernels.py"
    errs = lint_kernels(kpath)
    print(f"\nstatic lint ({kpath.name}): {'ok' if not errs else f'{len(errs)} FAIL'}")
    for e in errs:
        print("  FAIL", e)

    if args.counts:
        import ml_dtypes
        from faiss.neuron_kernels import flash_topk_kernel, ivf_scan_kernel
        rng = np.random.RandomState(0)
        q_t = rng.randn(768, 128).astype(np.float32).astype(ml_dtypes.bfloat16)
        db_t = rng.randn(768, 16384).astype(np.float32).astype(ml_dtypes.bfloat16)
        fk = flash_topk_kernel[lnc] if lnc > 1 else flash_topk_kernel
        ops, db = record_nki_counts(fk, q_t, db_t, k8=16, chunk_w=4096, seg=16384, kc=8)
        print(f"\nflash_topk (d=768 full-IP, Q=128, S=16384, LNC={lnc}): {sum(ops.values())} ops, {db / 1e6:.2f} MB DMA")
        print(" ", dict(ops.most_common()))

        q = rng.randn(128, 896).astype(np.float32).astype(ml_dtypes.bfloat16)
        dm = rng.randn(8, 128, 6 * 2048).astype(np.float32).astype(ml_dtypes.bfloat16)
        dt = rng.randn(8, 2, 2048).astype(np.float32).astype(ml_dtypes.bfloat16)
        ss = np.arange(8, dtype=np.int32)[:, None]
        sq = rng.randint(0, 128, size=(8 * 128, 1), dtype=np.int32)
        ik = ivf_scan_kernel[lnc] if lnc > 1 else ivf_scan_kernel
        ops2, db2 = record_nki_counts(ik, q, dm, dt, ss, sq, k8=16, d=770)
        print(f"ivf_scan (d=770 bf16, slots=8, n_b=4, LNC={lnc}): {sum(ops2.values())} ops, {db2 / 1e6:.2f} MB DMA")
        print(" ", dict(ops2.most_common()))


if __name__ == "__main__":
    main()
