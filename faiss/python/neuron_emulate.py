# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
NumPy emulation of neuron_kernels.flash_topk_kernel.

Mirrors the kernel's chunking, its two selection levels, and the documented
semantics of nki.isa.max8 (8 largest, descending) and nki.isa.nc_match_replace8
(vals processed in reverse order, first remaining occurrence replaced). Used
for tests and on machines without the nki package.
"""

import numpy as np

NEG_FILL = np.float32(-3.0e38)


def _select(scores, k8):
    """k8/8 rounds of max8 + nc_match_replace8 over the last axis (in place).

    Returns (values [Q, k8] float32, positions [Q, k8] int64).
    """
    Q = scores.shape[0]
    rows = np.arange(Q)
    vals = np.empty((Q, k8), np.float32)
    pos = np.empty((Q, k8), np.int64)
    for r in range(k8 // 8):
        v8 = -np.sort(-scores, axis=1)[:, :8]
        for i in range(7, -1, -1):
            hit = scores == v8[:, i:i + 1]
            first = hit.argmax(axis=1)
            pos[:, r * 8 + i] = first
            scores[rows, first] = NEG_FILL
        vals[:, r * 8:r * 8 + 8] = v8
    return vals, pos


def flash_topk_emulated(q_t, db_t, k8=16, chunk_w=4096, kc=0):
    """Same results as flash_topk_kernel on one segment and one program:
    (vals [Q, k8 + 1], ids [Q, k8]); column k8 of vals is the largest kc-th
    best score of any chunk."""
    d, Q = q_t.shape
    d_db, S = db_t.shape
    kc = kc or k8
    assert d == d_db
    assert k8 > 0 and k8 % 8 == 0 and k8 <= chunk_w and S % chunk_w == 0
    assert kc % 8 == 0 and kc <= k8 and (S // chunk_w) * kc >= k8

    qf = np.asarray(q_t, dtype=np.float32)
    dbf = np.asarray(db_t, dtype=np.float32)
    n_c = S // chunk_w
    cand_v = np.empty((Q, n_c * kc), np.float32)
    cand_i = np.empty((Q, n_c * kc), np.int64)
    for c in range(n_c):
        c0 = c * chunk_w
        scores = qf.T @ dbf[:, c0:c0 + chunk_w]
        v, p = _select(scores.astype(np.float32), kc)
        cand_v[:, c * kc:(c + 1) * kc] = v
        cand_i[:, c * kc:(c + 1) * kc] = p + c0
    m = cand_v[:, kc - 1::kc].max(axis=1)
    vals, col = _select(cand_v, k8)
    ids = np.take_along_axis(cand_i, col, axis=1)
    return np.hstack([vals, m[:, None]]), ids.astype(np.uint32)


def ivf_scan_emulated(q, db_main, db_tail, slot_blk, slot_q, k8=16, block=512):
    """Same results as neuron_kernels.ivf_scan_kernel (partition-major blocks,
    n_b blocks per slot): (vals [n_slots * 128, k8] float32,
    ids [n_slots * 128, k8] uint32, b * block + column in block b)."""
    qf = np.asarray(q, dtype=np.float32)
    d = qf.shape[1]
    n_full, tail = d // 128, d % 128
    mf = np.asarray(db_main, dtype=np.float32)
    tf = np.asarray(db_tail, dtype=np.float32)
    n_slots, n_b2 = slot_blk.shape
    vals = np.empty((n_slots * 128, k8), np.float32)
    ids = np.empty((n_slots * 128, k8), np.uint32)
    for s in range(n_slots):
        blks = []
        for b in range(n_b2 // 2):
            m0, t0 = int(slot_blk[s, 2 * b]), int(slot_blk[s, 2 * b + 1])
            parts = []
            if n_full:
                main = mf[m0:m0 + 128].reshape(128, n_full, block)
                parts.append(main.transpose(1, 0, 2).reshape(n_full * 128, block))
            if tail:
                parts.append(tf[t0:t0 + tail])
            blks.append(np.concatenate(parts))
        rows = slice(s * 128, (s + 1) * 128)
        scores = qf[slot_q[rows, 0]] @ np.concatenate(blks, axis=1)
        v, p = _select(scores.astype(np.float32), k8)
        vals[rows], ids[rows] = v, p
    return vals, ids
