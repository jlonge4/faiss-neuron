# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
NKI kernels for the Faiss Neuron backend (AWS Trainium / Inferentia).

flash_topk_kernel: fused inner-product scoring + per-chunk top-k on a NeuronCore.

  * Database stored transposed, db_t [d, N], so every DMA row is long and contiguous.
  * Queries stored transposed, q_t [d, Q], resident in SBUF for the whole call.
  * Per DB chunk (chunk_w vectors, loaded HBM -> SBUF once, reused by every query tile):
      - TensorE: scores[Q_tile, 512] = q_t.T @ db_t, accumulated over d in PSUM (fp32)
      - PSUM -> SBUF into scores[Q_tile, chunk_w]
      - VectorE: k8/8 rounds of max8 + nc_match_replace8 (selected values are knocked out
        and their chunk-local positions returned)
      - k8 candidates (value, position) per query spilled to HBM
  * The [Q, N] score matrix never touches HBM. The host merges n_chunks * k8 candidates.

Why max8/match_replace8 instead of nisa.topk: nisa.topk solves one problem per 16-partition
group at ~4n GpSimd cycles. Here each query is a partition row, so max8 serves 128 queries
in parallel at ~chunk_w VectorE cycles per pass. For k <= 16 that is ~1/32 cycle per score,
in line with TensorE at d ~ 768, while GpSimd topk would be roughly 10x slower.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128        # partition dim / matmul contraction tile
Q_TILE = 128       # stationary free dim max (queries per matmul)
PSUM_F = 512       # moving free dim max per matmul on gen2/gen3 (one PSUM bank)
CHUNK_W = 4096     # default scores per query per selection chunk (max8: 8..16384)
NEG_FILL = -3.0e38 # value written over already-selected scores


def kernel_assert(condition: bool, error_text: str):
    assert condition, f"[INTERNAL_ERROR] [NCC_INKI016] Kernel validation exception: {error_text}"


def div_ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


@nki.jit
def flash_topk_kernel(q_t, db_t, k8=16, chunk_w=CHUNK_W):
    """
    Args:
        q_t:     [d, Q] @ HBM, queries transposed
        db_t:    [d, N] @ HBM, database transposed (same dtype as q_t)
        k8:      candidates kept per query per chunk; positive multiple of 8, >= final k
        chunk_w: vectors per selection chunk; multiple of 512, <= 16384

    Returns:
        vals: [Q, n_chunks * k8] fp32 @ HBM, candidate scores
        pos:  [Q, n_chunks * k8] uint32 @ HBM, chunk-local positions
              (global id = pos + (col // k8) * chunk_w)
    """
    d, Q = q_t.shape
    d_db, N = db_t.shape
    kernel_assert(d == d_db, f"q_t has d={d} but db_t has d={d_db}")
    kernel_assert(k8 > 0 and k8 % 8 == 0, f"k8 must be a positive multiple of 8, got {k8}")
    kernel_assert(chunk_w % PSUM_F == 0 and chunk_w <= 16384, f"bad chunk_w={chunk_w}")

    n_k = div_ceil(d, P_MAX)
    n_qt = div_ceil(Q, Q_TILE)
    n_c = div_ceil(N, chunk_w)
    last_w = N - (n_c - 1) * chunk_w
    kernel_assert(last_w >= k8, f"last chunk has {last_w} vectors, needs >= k8={k8}")
    n_rounds = k8 // 8

    out_vals = nl.ndarray((Q, n_c * k8), dtype=nl.float32, buffer=nl.shared_hbm)
    out_pos = nl.ndarray((Q, n_c * k8), dtype=nl.uint32, buffer=nl.shared_hbm)

    q_sb = nl.ndarray((P_MAX, n_k, Q), dtype=q_t.dtype, buffer=nl.sbuf)
    for k_idx in range(n_k):
        k0 = k_idx * P_MAX
        kd = min(P_MAX, d - k0)
        nisa.dma_copy(dst=q_sb[0:kd, k_idx, 0:Q], src=q_t[k0:k0 + kd, 0:Q])

    for chunk_idx in range(n_c):
        c0 = chunk_idx * chunk_w
        w = min(chunk_w, N - c0)

        db_sb = nl.ndarray((P_MAX, n_k, chunk_w), dtype=db_t.dtype, buffer=nl.sbuf)
        for k_idx in range(n_k):
            k0 = k_idx * P_MAX
            kd = min(P_MAX, d - k0)
            nisa.dma_copy(dst=db_sb[0:kd, k_idx, 0:w], src=db_t[k0:k0 + kd, c0:c0 + w])

        for qt_idx in range(n_qt):
            q0 = qt_idx * Q_TILE
            qs = min(Q_TILE, Q - q0)

            scores = nl.ndarray((Q_TILE, chunk_w), dtype=nl.float32, buffer=nl.sbuf)
            for j_idx in range(div_ceil(w, PSUM_F)):
                j0 = j_idx * PSUM_F
                nw = min(PSUM_F, w - j0)
                ps = nl.ndarray((Q_TILE, PSUM_F), dtype=nl.float32, buffer=nl.psum)
                for k_idx in range(n_k):
                    kd = min(P_MAX, d - k_idx * P_MAX)
                    nisa.nc_matmul(
                        dst=ps[0:qs, 0:nw],
                        stationary=q_sb[0:kd, k_idx, q0:q0 + qs],
                        moving=db_sb[0:kd, k_idx, j0:j0 + nw],
                        accumulate=(k_idx > 0),
                    )
                nisa.tensor_copy(dst=scores[0:qs, j0:j0 + nw], src=ps[0:qs, 0:nw])

            cand_v = nl.ndarray((Q_TILE, k8), dtype=nl.float32, buffer=nl.sbuf)
            cand_p = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
            for r_idx in range(n_rounds):
                r0 = r_idx * 8
                nisa.max8(dst=cand_v[0:qs, r0:r0 + 8], src=scores[0:qs, 0:w])
                nisa.nc_match_replace8(
                    dst=scores[0:qs, 0:w],
                    data=scores[0:qs, 0:w],
                    vals=cand_v[0:qs, r0:r0 + 8],
                    imm=NEG_FILL,
                    dst_idx=cand_p[0:qs, r0:r0 + 8],
                )

            col0 = chunk_idx * k8
            nisa.dma_copy(dst=out_vals[q0:q0 + qs, col0:col0 + k8], src=cand_v[0:qs, 0:k8])
            nisa.dma_copy(dst=out_pos[q0:q0 + qs, col0:col0 + k8], src=cand_p[0:qs, 0:k8])

    return out_vals, out_pos
