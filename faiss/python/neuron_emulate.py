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


def flash_topk_emulated(q_t, db_t, k8=16, chunk_w=4096):
    d, Q = q_t.shape
    d_db, S = db_t.shape
    assert d == d_db
    assert k8 > 0 and k8 % 8 == 0 and k8 <= chunk_w and S % chunk_w == 0

    qf = np.asarray(q_t, dtype=np.float32)
    dbf = np.asarray(db_t, dtype=np.float32)
    n_c = S // chunk_w
    cand_v = np.empty((Q, n_c * k8), np.float32)
    cand_i = np.empty((Q, n_c * k8), np.int64)
    for c in range(n_c):
        c0 = c * chunk_w
        scores = qf.T @ dbf[:, c0:c0 + chunk_w]
        v, p = _select(scores.astype(np.float32), k8)
        cand_v[:, c * k8:(c + 1) * k8] = v
        cand_i[:, c * k8:(c + 1) * k8] = p + c0
    vals, col = _select(cand_v, k8)
    ids = np.take_along_axis(cand_i, col, axis=1)
    return vals, ids.astype(np.uint32)
