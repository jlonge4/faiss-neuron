# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
NumPy emulation of neuron_kernels.flash_topk_kernel.

Mirrors the kernel's chunking and the documented semantics of nki.isa.max8 and
nki.isa.nc_match_replace8 (vals processed in reverse order, first remaining occurrence
replaced). Used for CI and for running the index on machines without the nki package.
"""

import numpy as np

NEG_FILL = -3.0e38


def _div_ceil(n, d):
    return (n + d - 1) // d


def flash_topk_emulated(q_t, db_t, k8=16, chunk_w=4096):
    d, Q = q_t.shape
    d_db, N = db_t.shape
    assert d == d_db
    assert k8 > 0 and k8 % 8 == 0
    n_c = _div_ceil(N, chunk_w)
    assert N - (n_c - 1) * chunk_w >= k8

    qf = np.asarray(q_t, dtype=np.float32)
    dbf = np.asarray(db_t, dtype=np.float32)
    vals = np.empty((Q, n_c * k8), np.float32)
    pos = np.empty((Q, n_c * k8), np.uint32)
    rows = np.arange(Q)

    for c in range(n_c):
        c0 = c * chunk_w
        w = min(chunk_w, N - c0)
        scores = qf.T @ dbf[:, c0:c0 + w]  # fp32 accumulation, as in PSUM
        for r in range(k8 // 8):
            col = c * k8 + r * 8
            v8 = -np.sort(-scores, axis=1)[:, :8]          # max8: descending
            p8 = np.empty((Q, 8), np.uint32)
            for i in range(7, -1, -1):                      # match_replace8 order
                hit = scores == v8[:, i:i + 1]
                first = hit.argmax(axis=1)
                found = hit[rows, first]
                p8[:, i] = np.where(found, first, 0xFFFFFFFF)
                scores[rows[found], first[found]] = NEG_FILL
            vals[:, col:col + 8] = v8
            pos[:, col:col + 8] = p8
    return vals, pos
