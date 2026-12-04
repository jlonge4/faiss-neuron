# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
NKI kernel for the Faiss Neuron backend (AWS Trainium / Inferentia).

flash_topk_kernel scores one database segment against a batch of queries and
returns the top k8 (score, id) pairs per query. The [Q, S] score matrix stays
on chip.

  * Queries q_t [d, Q] are loaded into SBUF once.
  * The segment db_t [d, S] is streamed in chunks of chunk_w vectors. Each chunk
    is loaded once and reused by every 128-query tile.
  * TensorE computes scores into PSUM (fp32), 512 vectors per bank,
    accumulating over d. Metric terms (-|x|^2 for L2, -1e30 for unused slots)
    are extra rows of db_t matched by rows of ones in q_t, so they come out of
    the same matmul.
  * ScalarE copies PSUM to SBUF. VectorE keeps the chunk's top k8 per query
    with k8/8 rounds of max8 + nc_match_replace8. Each query is one partition,
    so one instruction serves 128 queries.
  * After the last chunk, the same max8 rounds reduce the n_chunks * k8
    candidates to k8, and nc_n_gather picks up their ids.

VectorE (selection) is the bottleneck. On trn2 at d=768 the extra K tile that
the metric rows add costs about 1%, and moving the PSUM copy from VectorE to
ScalarE is what makes the on-device merge free.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128         # partition dim / matmul contraction tile
Q_TILE = 128        # queries per matmul (stationary free dim)
PSUM_F = 512        # matmul moving free dim per PSUM bank (gen2/gen3)
MAX8_MAX = 16384    # max elements per partition read by max8
NEG_FILL = -3.0e38  # written over already-selected scores


def kernel_assert(condition: bool, error_text: str):
    assert condition, f"[INTERNAL_ERROR] [NCC_INKI016] Kernel validation exception: {error_text}"


def div_ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def sbuf_bytes_per_partition(d, Q, S, k8, chunk_w, itemsize):
    """Upper bound on the per-partition SBUF bytes flash_topk_kernel allocates."""
    n_k = div_ceil(d, P_MAX)
    n_qt = div_ceil(Q, Q_TILE)
    n_cand = (S // chunk_w) * k8
    return (
        n_k * Q * itemsize               # resident queries
        + 2 * n_k * chunk_w * itemsize   # database chunk, double buffered
        + chunk_w * 4                    # scores
        + 2 * n_qt * n_cand * 4          # per-chunk candidates (scores, ids)
        + n_cand * 4                     # per-column chunk offsets
        + 6 * k8 * 4                     # final candidates and scratch
    )


@nki.jit
def flash_topk_kernel(q_t, db_t, k8=16, chunk_w=4096):
    """
    Args:
        q_t:     [d, Q] @ HBM, queries transposed (bfloat16 or float32)
        db_t:    [d, S] @ HBM, database segment transposed (same dtype as q_t)
        k8:      results per query; positive multiple of 8, <= chunk_w
        chunk_w: vectors per selection chunk; multiple of 512, <= 16384, divides S

    Returns:
        vals: [Q, k8] float32 @ HBM, best scores in descending order
        ids:  [Q, k8] uint32 @ HBM, segment-local column of each score
    """
    d, Q = q_t.shape
    d_db, S = db_t.shape
    kernel_assert(d == d_db, f"q_t has d={d} but db_t has d={d_db}")
    kernel_assert(k8 > 0 and k8 % 8 == 0, f"k8 must be a positive multiple of 8, got {k8}")
    kernel_assert(chunk_w % PSUM_F == 0 and chunk_w <= MAX8_MAX, f"bad chunk_w={chunk_w}")
    kernel_assert(k8 <= chunk_w, f"k8={k8} exceeds chunk_w={chunk_w}")
    kernel_assert(S % chunk_w == 0, f"segment size {S} is not a multiple of chunk_w={chunk_w}")

    n_k = div_ceil(d, P_MAX)
    n_qt = div_ceil(Q, Q_TILE)
    n_c = S // chunk_w
    n_cand = n_c * k8
    n_rounds = k8 // 8
    kernel_assert(n_cand <= MAX8_MAX, f"{n_cand} candidates per query exceed {MAX8_MAX}")
    itemsize = 4 if q_t.dtype == nl.float32 else 2
    need = sbuf_bytes_per_partition(d, Q, S, k8, chunk_w, itemsize)
    kernel_assert(need <= nl.tile_size.sbuf_fmax_bytes,
                  f"needs {need} SBUF bytes per partition, have {nl.tile_size.sbuf_fmax_bytes}")

    out_vals = nl.ndarray((Q, k8), dtype=nl.float32, buffer=nl.shared_hbm)
    out_ids = nl.ndarray((Q, k8), dtype=nl.uint32, buffer=nl.shared_hbm)

    q_sb = nl.ndarray((P_MAX, n_k, Q), dtype=q_t.dtype, buffer=nl.sbuf)
    for k_idx in range(n_k):
        k0 = k_idx * P_MAX
        kd = min(P_MAX, d - k0)
        nisa.dma_copy(dst=q_sb[0:kd, k_idx, 0:Q], src=q_t[k0:k0 + kd, 0:Q])

    cand_v = nl.ndarray((Q_TILE, n_qt, n_cand), dtype=nl.float32, buffer=nl.sbuf)
    cand_i = nl.ndarray((Q_TILE, n_qt, n_cand), dtype=nl.uint32, buffer=nl.sbuf)

    for chunk_idx in range(n_c):
        c0 = chunk_idx * chunk_w

        db_sb = nl.ndarray((P_MAX, n_k, chunk_w), dtype=db_t.dtype, buffer=nl.sbuf)
        for k_idx in range(n_k):
            k0 = k_idx * P_MAX
            kd = min(P_MAX, d - k0)
            nisa.dma_copy(dst=db_sb[0:kd, k_idx, 0:chunk_w], src=db_t[k0:k0 + kd, c0:c0 + chunk_w])

        for qt_idx in range(n_qt):
            q0 = qt_idx * Q_TILE
            qs = min(Q_TILE, Q - q0)

            scores = nl.ndarray((Q_TILE, chunk_w), dtype=nl.float32, buffer=nl.sbuf)
            for j_idx in range(chunk_w // PSUM_F):
                j0 = j_idx * PSUM_F
                ps = nl.ndarray((Q_TILE, PSUM_F), dtype=nl.float32, buffer=nl.psum)
                for k_idx in range(n_k):
                    kd = min(P_MAX, d - k_idx * P_MAX)
                    nisa.nc_matmul(
                        dst=ps[0:qs, 0:PSUM_F],
                        stationary=q_sb[0:kd, k_idx, q0:q0 + qs],
                        moving=db_sb[0:kd, k_idx, j0:j0 + PSUM_F],
                        accumulate=(k_idx > 0),
                    )
                nisa.activation(dst=scores[0:qs, j0:j0 + PSUM_F], data=ps[0:qs, 0:PSUM_F], op=nl.copy)

            for r_idx in range(n_rounds):
                col = chunk_idx * k8 + r_idx * 8
                nisa.max8(dst=cand_v[0:qs, qt_idx, col:col + 8], src=scores[0:qs, 0:chunk_w])
                nisa.nc_match_replace8(
                    dst=scores[0:qs, 0:chunk_w],
                    data=scores[0:qs, 0:chunk_w],
                    vals=cand_v[0:qs, qt_idx, col:col + 8],
                    imm=NEG_FILL,
                    dst_idx=cand_i[0:qs, qt_idx, col:col + 8],
                )

    # Candidate column c came from chunk c // k8, whose first vector is (c // k8) * chunk_w.
    chunk_off = nl.ndarray((Q_TILE, n_cand), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(dst=chunk_off[0:Q_TILE, 0:n_cand], pattern=[[chunk_w, n_c], [0, k8]], offset=0)

    for qt_idx in range(n_qt):
        q0 = qt_idx * Q_TILE
        qs = min(Q_TILE, Q - q0)
        fin_v = nl.ndarray((Q_TILE, k8), dtype=nl.float32, buffer=nl.sbuf)
        fin_col = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
        for r_idx in range(n_rounds):
            r0 = r_idx * 8
            nisa.max8(dst=fin_v[0:qs, r0:r0 + 8], src=cand_v[0:qs, qt_idx, 0:n_cand])
            nisa.nc_match_replace8(
                dst=cand_v[0:qs, qt_idx, 0:n_cand],
                data=cand_v[0:qs, qt_idx, 0:n_cand],
                vals=fin_v[0:qs, r0:r0 + 8],
                imm=NEG_FILL,
                dst_idx=fin_col[0:qs, r0:r0 + 8],
            )
        fin_pos = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=fin_pos[0:qs, 0:k8], data=cand_i[0:qs, qt_idx, 0:n_cand],
                         indices=fin_col[0:qs, 0:k8])
        fin_off = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=fin_off[0:qs, 0:k8], data=chunk_off[0:qs, 0:n_cand],
                         indices=fin_col[0:qs, 0:k8])
        fin_id = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=fin_id[0:qs, 0:k8], data1=fin_pos[0:qs, 0:k8],
                           data2=fin_off[0:qs, 0:k8], op=nl.add)
        nisa.dma_copy(dst=out_vals[q0:q0 + qs, 0:k8], src=fin_v[0:qs, 0:k8])
        nisa.dma_copy(dst=out_ids[q0:q0 + qs, 0:k8], src=fin_id[0:qs, 0:k8])

    return out_vals, out_ids
