# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
NKI kernel for the Faiss Neuron backend (AWS Trainium / Inferentia).

flash_topk_kernel scores one or more database segments against a batch of
queries and returns the top k8 (score, id) pairs per query and segment. The
[Q, S] score matrix stays on chip. Passing several segments in one call saves
one host launch per extra segment.

  * Under LNC=2 the kernel runs as two programs, one per physical core; each
    scans half of the segment's chunks and writes its own rows of the output.
  * Queries q_t [d, Q] are loaded into SBUF once.
  * The segment db_t [d, S] is streamed in chunks of chunk_w vectors. Each chunk
    is loaded once and reused by every 128-query tile. Chunks and score tiles
    have two buffers each, so loading, scoring and selection overlap.
  * TensorE computes scores into PSUM (fp32), 512 vectors per bank,
    accumulating over d. Metric terms (-|x|^2 for L2, -1e30 for unused slots)
    are extra rows of db_t matched by rows of ones in q_t, so they come out of
    the same matmul.
  * ScalarE copies PSUM to SBUF. VectorE keeps the chunk's top kc per query
    with kc/8 rounds of max8 + nc_match_replace8. Each query is one partition,
    so one instruction serves 128 queries.
  * After the last chunk, k8/8 max8 rounds reduce the n_chunks * kc
    candidates to k8, and nc_n_gather picks up their ids.
  * With kc < k8 a chunk holding more than kc of the true top k8 loses some.
    The extra output column (the largest kc-th best score of any chunk) lets
    the caller detect this: the result is exact when that score is below the
    k-th result. kc=8 halves VectorE work for k in 9..16.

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


def sbuf_bytes_per_partition(d, Q, S, k8, chunk_w, itemsize, n_prog=1, kc=0):
    """Upper bound on the per-partition SBUF bytes flash_topk_kernel allocates."""
    n_k = div_ceil(d, P_MAX)
    n_qt = div_ceil(Q, Q_TILE)
    n_cand = (S // chunk_w // n_prog) * (kc or k8)
    return (
        n_k * Q * itemsize               # resident queries
        + 2 * n_k * chunk_w * itemsize   # database chunk, double buffered
        + 2 * chunk_w * 4                # scores, double buffered
        + 2 * n_qt * n_cand * 4          # per-chunk candidates (scores, ids)
        + n_cand * 4                     # per-column chunk offsets
        + 6 * k8 * 4                     # final candidates and scratch
    )


@nki.jit
def flash_topk_kernel(q_t, db_t, k8=16, chunk_w=4096, seg=0, kc=0):
    """
    Args:
        q_t:     [d, Q] @ HBM, queries transposed (bfloat16 or float32)
        db_t:    [d, G * S] @ HBM, G database segments of S vectors, transposed
                 (same dtype as q_t)
        k8:      results per query; positive multiple of 8, <= chunk_w
        chunk_w: vectors per selection chunk; multiple of 512, <= 16384, divides S
        seg:     segment size S; 0 means one segment (S = db_t.shape[1])
        kc:      candidates kept per chunk; multiple of 8, <= k8; 0 means k8 (exact)

    Returns (P = number of programs, 1 without a launch grid, 2 under LNC=2):
        vals: [G * P * Q, k8 + 1] float32 @ HBM, best scores in descending order;
              rows (g*P + p)*Q .. +Q-1 cover program p's share of segment g.
              Column k8 holds the largest kc-th best score of any chunk.
        ids:  [G * P * Q, k8] uint32 @ HBM, column of each score within that share
    """
    d, Q = q_t.shape
    d_db, S_all = db_t.shape
    S = seg if seg else S_all
    kernel_assert(S_all % S == 0, f"db_t has {S_all} columns, not a multiple of seg={S}")
    G = S_all // S
    kernel_assert(d == d_db, f"q_t has d={d} but db_t has d={d_db}")
    kernel_assert(k8 > 0 and k8 % 8 == 0, f"k8 must be a positive multiple of 8, got {k8}")
    kernel_assert(chunk_w % PSUM_F == 0 and chunk_w <= MAX8_MAX, f"bad chunk_w={chunk_w}")
    kernel_assert(k8 <= chunk_w, f"k8={k8} exceeds chunk_w={chunk_w}")
    kernel_assert(S % chunk_w == 0, f"segment size {S} is not a multiple of chunk_w={chunk_w}")

    n_k = div_ceil(d, P_MAX)
    n_qt = div_ceil(Q, Q_TILE)
    # One program per physical core of the logical core (2 under LNC=2); each
    # scans its own contiguous share of the segment's chunks.
    n_prog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if n_prog > 1 else 0
    n_c_all = S // chunk_w
    kernel_assert(n_c_all % n_prog == 0, f"{n_c_all} chunks do not split over {n_prog} programs")
    n_c = n_c_all // n_prog
    kc = kc or k8
    kernel_assert(kc % 8 == 0 and kc <= k8, f"kc must be a multiple of 8 and <= k8, got {kc}")
    n_cand = n_c * kc
    kernel_assert(n_cand >= k8, f"{n_cand} candidates per query are fewer than k8={k8}")
    n_rounds = k8 // 8
    c_rounds = kc // 8
    kernel_assert(n_cand <= MAX8_MAX, f"{n_cand} candidates per query exceed {MAX8_MAX}")
    itemsize = 4 if q_t.dtype == nl.float32 else 2
    need = sbuf_bytes_per_partition(d, Q, S, k8, chunk_w, itemsize, n_prog, kc)
    kernel_assert(need <= nl.tile_size.sbuf_fmax_bytes,
                  f"needs {need} SBUF bytes per partition, have {nl.tile_size.sbuf_fmax_bytes}")

    out_vals = nl.ndarray((G * n_prog * Q, k8 + 1), dtype=nl.float32, buffer=nl.shared_hbm)
    out_ids = nl.ndarray((G * n_prog * Q, k8), dtype=nl.uint32, buffer=nl.shared_hbm)

    q_sb = nl.ndarray((P_MAX, n_k, Q), dtype=q_t.dtype, buffer=nl.sbuf)
    for k_idx in range(n_k):
        k0 = k_idx * P_MAX
        kd = min(P_MAX, d - k0)
        nisa.dma_copy(dst=q_sb[0:kd, k_idx, 0:Q], src=q_t[k0:k0 + kd, 0:Q])

    cand_v = nl.ndarray((Q_TILE, n_qt, n_cand), dtype=nl.float32, buffer=nl.sbuf)
    cand_i = nl.ndarray((Q_TILE, n_qt, n_cand), dtype=nl.uint32, buffer=nl.sbuf)

    # Two database-chunk buffers and two score buffers: chunk c+1 loads while chunk c is
    # scored, and TensorE fills one score buffer while VectorE selects from the other.
    db_bufs = [nl.ndarray((P_MAX, n_k, chunk_w), dtype=db_t.dtype, buffer=nl.sbuf) for _ in range(2)]
    sc_bufs = [nl.ndarray((Q_TILE, chunk_w), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]

    # Candidate column c came from chunk c // kc, whose first vector is (c // kc) * chunk_w.
    chunk_off = nl.ndarray((Q_TILE, n_cand), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(dst=chunk_off[0:Q_TILE, 0:n_cand], pattern=[[chunk_w, n_c], [0, kc]], offset=0)

    for g in range(G):
        for chunk_idx in range(n_c):
            c0 = g * S + (pid * n_c + chunk_idx) * chunk_w

            db_sb = db_bufs[(g * n_c + chunk_idx) % 2]
            for k_idx in range(n_k):
                k0 = k_idx * P_MAX
                kd = min(P_MAX, d - k0)
                nisa.dma_copy(dst=db_sb[0:kd, k_idx, 0:chunk_w], src=db_t[k0:k0 + kd, nl.ds(c0, chunk_w)])

            for qt_idx in range(n_qt):
                q0 = qt_idx * Q_TILE
                qs = min(Q_TILE, Q - q0)

                scores = sc_bufs[((g * n_c + chunk_idx) * n_qt + qt_idx) % 2]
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

                for r_idx in range(c_rounds):
                    col = chunk_idx * kc + r_idx * 8
                    nisa.max8(dst=cand_v[0:qs, qt_idx, col:col + 8], src=scores[0:qs, 0:chunk_w])
                    nisa.nc_match_replace8(
                        dst=scores[0:qs, 0:chunk_w],
                        data=scores[0:qs, 0:chunk_w],
                        vals=cand_v[0:qs, qt_idx, col:col + 8],
                        imm=NEG_FILL,
                        dst_idx=cand_i[0:qs, qt_idx, col:col + 8],
                    )

        for qt_idx in range(n_qt):
            q0 = qt_idx * Q_TILE
            qs = min(Q_TILE, Q - q0)
            fin_v = nl.ndarray((Q_TILE, k8 + 1), dtype=nl.float32, buffer=nl.sbuf)
            # kc-th best score of each chunk, before the merge below overwrites cand_v.
            nisa.tensor_reduce(dst=fin_v[0:qs, k8:k8 + 1], op=nl.maximum,
                               data=cand_v[0:qs, qt_idx, kc - 1:n_cand:kc], axis=(1,), keepdims=True)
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
            row0 = (g * n_prog + pid) * Q + q0
            nisa.dma_copy(dst=out_vals[nl.ds(row0, qs), 0:k8 + 1], src=fin_v[0:qs, 0:k8 + 1])
            nisa.dma_copy(dst=out_ids[nl.ds(row0, qs), 0:k8], src=fin_id[0:qs, 0:k8])

    return out_vals, out_ids
