# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
NKI kernels for the Faiss Neuron backend (AWS Trainium / Inferentia).

Both kernels follow the Hardware Entitlement & µSmith-Neuron methodology:
  * Level-1 entitlement (W, explicit Q transfer table, I, ridge, T_best/T_worst
    per engine) is documented on each kernel below.
  * HBM-pair safety (hbm-lint): writable outputs use private ``nl.hbm`` under
    LNC=1 (n_prog == 1) so sharded cores on an HBM pair never race, and
    ``nl.shared_hbm`` only under LNC=2 (n_prog > 1) where both physical cores
    write disjoint rows of the same output.
  * DMA coalescing (dma-lint): full 128-row K-tiles load in one 3D hardware-DGE
    DMA per chunk (flash_topk_kernel) or one contiguous multi-block segment DMA
    per slot (ivf_scan_kernel), keeping contiguous rows >= 512 B on bulk loads.
  * ISA safety (isa-lint): every ``nc_matmul`` into a PSUM slice passes
    ``accumulate`` explicitly, no float ``tensor_tensor(..., nl.divide)``, and
    no bf16 tile operand to ``tensor_scalar``.
  * Execution overlap: explicit 3-stage software pipelining (DMA prefetch of
    chunk/slot t+1, VectorE selection of tile t-1, TensorE+ScalarE scoring of
    tile t), stationary-reuse k-outer matmul loops across up to 4 PSUM banks,
    ``nc_find_index8`` on final selection rounds (avoiding full-tile SBUF
    writebacks), bit-shift chunk offsets (cutting GpSimd ``nc_n_gather`` in
    half), and indirect ``dma_transpose`` (swdge) for bf16 IVF query gathers.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P_MAX = 128         # partition dim / matmul contraction tile
Q_TILE = 128        # queries per matmul (stationary free dim)
PSUM_F = 512        # matmul moving free dim per PSUM bank (gen2/gen3)
PSUM_GROUP = 4      # PSUM banks accumulated per k-outer group (half of 8 banks)
MAX8_MAX = 16384    # max elements per partition read by max8
NEG_FILL = -3.0e38  # written over already-selected scores


def kernel_assert(condition: bool, error_text: str):
    assert condition, f"[INTERNAL_ERROR] [NCC_INKI016] Kernel validation exception: {error_text}"


def div_ceil(n: int, d: int) -> int:
    return (n + d - 1) // d


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def sbuf_bytes_per_partition(d, Q, S, k8, chunk_w, itemsize, n_prog=1, kc=0):
    """Upper bound on the per-partition SBUF bytes flash_topk_kernel allocates."""
    n_k = div_ceil(d, P_MAX)
    n_qt = div_ceil(Q, Q_TILE)
    eff_kc = kc or k8
    n_cand = (S // chunk_w // n_prog) * eff_kc
    need_off = 0 if (_is_pow2(eff_kc) and _is_pow2(chunk_w)) else n_cand * 4
    return (
        n_k * Q * itemsize               # resident queries
        + 2 * n_k * chunk_w * itemsize   # database chunk, double buffered
        + 2 * chunk_w * 4                # scores, double buffered
        + 2 * n_qt * n_cand * 4          # per-chunk candidates (scores, ids)
        + need_off                       # per-column chunk offsets (non-pow2 only)
        + 6 * k8 * 4                     # final candidates and scratch
    )


def _select_top_k(scores, qs, width, out_v, out_i, col_base, n_rounds, dst_qt=None):
    """n_rounds of max8 + index extraction over width elements per partition.

    Earlier rounds use ``nc_match_replace8`` to mask selected scores in place;
    the final round uses ``nc_find_index8`` so scores are read-only (no full-tile
    SBUF writeback) and duplicate ties resolve in ascending index order.
    """
    for r_idx in range(n_rounds):
        col = col_base + r_idx * 8
        v_dst = out_v[0:qs, col:col + 8] if dst_qt is None else out_v[0:qs, dst_qt, col:col + 8]
        i_dst = out_i[0:qs, col:col + 8] if dst_qt is None else out_i[0:qs, dst_qt, col:col + 8]
        nisa.max8(dst=v_dst, src=scores[0:qs, 0:width])
        if r_idx + 1 < n_rounds:
            nisa.nc_match_replace8(
                dst=scores[0:qs, 0:width],
                data=scores[0:qs, 0:width],
                vals=v_dst,
                imm=NEG_FILL,
                dst_idx=i_dst,
            )
        else:
            nisa.nc_find_index8(
                dst=i_dst,
                data=scores[0:qs, 0:width],
                vals=v_dst,
            )


@nki.jit
def flash_topk_kernel(q_t, db_t, k8=16, chunk_w=4096, seg=0, kc=0):  # dma-lint: budget=512
    """
    Score one or more database segments against a batch of queries and return
    the top k8 (score, id) pairs per query and segment without spilling scores
    to HBM.

    Level-1 entitlement (trn2-lnc2: P_bf16=158 TFLOP/s, BW=640..716 GB/s,
    ridge I*=220..247; S=262,144, d=768 bf16, chunk_w=4096, kc=8, k8=16, G=1):
      Q table (per segment, LNC=2; q_t loaded per physical core):
        q_t    load  (per core x2): 0.39 MB (Q=128) / 3.15 MB (Q=1024)
        db_t   load  (split /2)   : 402.65 MB (d=768 IP) / 403.70 MB (d=770 L2)
        output store              : 0.03 MB (Q=128) / 0.27 MB (Q=1024)
        Total Q                   : 403.1 MB (Q=128) / 406.1 MB (Q=1024)
      * Q=128 : W=51.5 GFLOP, I=128 < I* (HBM-bound).
                T_hbm=0.56..0.63 ms, T_te=0.33 ms, T_ve~0.17 ms -> T_best=0.56..0.63 ms.
      * Q=1024: W=412.3 GFLOP, I=1015 > I* (TE-bound).
                T_te=2.61 ms (d=768) / 3.05 ms (d=770), T_hbm=0.57..0.64 ms,
                T_ve~1.33 ms (kc=8) -> T_best=2.61 ms, T_worst~4.0..4.4 ms.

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

    n_full = d // P_MAX
    tail = d % P_MAX
    n_k = n_full + (1 if tail else 0)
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

    # LNC=2 requires shared_hbm so both physical cores write disjoint rows of
    # one output; LNC=1 uses private nl.hbm so sharded HBM-pair cores never race.
    out_buf = nl.shared_hbm if n_prog > 1 else nl.hbm  # hbm-lint: allowed
    out_vals = nl.ndarray((G * n_prog * Q, k8 + 1), dtype=nl.float32, buffer=out_buf)
    out_ids = nl.ndarray((G * n_prog * Q, k8), dtype=nl.uint32, buffer=out_buf)

    # Load queries once: all full 128-row K-tiles in one 3D hardware-DGE DMA.
    q_sb = nl.ndarray((P_MAX, n_k, Q), dtype=q_t.dtype, buffer=nl.sbuf)
    if n_full:
        nisa.dma_copy(
            dst=q_sb[0:P_MAX, 0:n_full, 0:Q],
            src=q_t.ap(pattern=[[Q, P_MAX], [P_MAX * Q, n_full], [1, Q]], offset=0),
            dge_mode=nisa.dge_mode.hwdge,
        )  # dma-lint: allowed
    if tail:
        nisa.dma_copy(
            dst=q_sb[0:tail, n_full, 0:Q],
            src=q_t[n_full * P_MAX:d, 0:Q],
            dge_mode=nisa.dge_mode.hwdge,
        )  # dma-lint: allowed

    cand_v = nl.ndarray((Q_TILE, n_qt, n_cand), dtype=nl.float32, buffer=nl.sbuf)
    cand_i = nl.ndarray((Q_TILE, n_qt, n_cand), dtype=nl.uint32, buffer=nl.sbuf)

    # Double-buffered database chunks and score tiles for 3-stage software
    # pipelining: DMA prefetches chunk c+1 while VectorE selects tile t-1 and
    # TensorE+ScalarE score tile t.
    db_bufs = [nl.ndarray((P_MAX, n_k, chunk_w), dtype=db_t.dtype, buffer=nl.sbuf) for _ in range(2)]
    sc_bufs = [nl.ndarray((Q_TILE, chunk_w), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]

    # When kc and chunk_w are powers of two, chunk_off = (col >> log2(kc)) << log2(chunk_w)
    # runs in one VectorE tensor_scalar instead of allocating chunk_off + a 2nd nc_n_gather.
    use_shift_off = _is_pow2(kc) and _is_pow2(chunk_w)
    if use_shift_off:
        kc_shift = kc.bit_length() - 1
        cw_shift = chunk_w.bit_length() - 1
        chunk_off = None
    else:
        kc_shift = cw_shift = 0
        chunk_off = nl.ndarray((Q_TILE, n_cand), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.iota(dst=chunk_off[0:Q_TILE, 0:n_cand], pattern=[[chunk_w, n_c], [0, kc]], offset=0)

    n_j = chunk_w // PSUM_F

    def load_chunk(dst_sb, c0):
        if n_full:
            nisa.dma_copy(
                dst=dst_sb[0:P_MAX, 0:n_full, 0:chunk_w],
                src=db_t.ap(pattern=[[S_all, P_MAX], [P_MAX * S_all, n_full], [1, chunk_w]], offset=c0),
                dge_mode=nisa.dge_mode.hwdge,
            )  # dma-lint: allowed
        if tail:
            nisa.dma_copy(
                dst=dst_sb[0:tail, n_full, 0:chunk_w],
                src=db_t[n_full * P_MAX:d, nl.ds(c0, chunk_w)],
                dge_mode=nisa.dge_mode.hwdge,
            )  # dma-lint: allowed

    def score_tile(db_sb, scores, q0, qs):
        # k-outer across up to PSUM_GROUP=4 PSUM banks: each stationary query
        # tile loads into the PE once per K-tile and serves up to 2048 vectors,
        # while the remaining 4 PSUM banks overlap ScalarE drains with TensorE.
        for j_base in range(0, n_j, PSUM_GROUP):
            gb = min(PSUM_GROUP, n_j - j_base)
            ps_grp = [nl.ndarray((Q_TILE, PSUM_F), dtype=nl.float32, buffer=nl.psum) for _ in range(gb)]
            for k_idx in range(n_k):
                kd = min(P_MAX, d - k_idx * P_MAX)
                st = q_sb[0:kd, k_idx, q0:q0 + qs]
                for b in range(gb):
                    j0 = (j_base + b) * PSUM_F
                    nisa.nc_matmul(
                        dst=ps_grp[b][0:qs, 0:PSUM_F],
                        stationary=st,
                        moving=db_sb[0:kd, k_idx, j0:j0 + PSUM_F],
                        accumulate=(k_idx > 0),
                    )
            for b in range(gb):
                j0 = (j_base + b) * PSUM_F
                nisa.activation(
                    dst=scores[0:qs, j0:j0 + PSUM_F],
                    data=ps_grp[b][0:qs, 0:PSUM_F],
                    op=nl.copy,
                )

    for g in range(G):
        # Prolog: prefetch chunk 0 of segment g.
        c0_first = g * S + pid * n_c * chunk_w
        load_chunk(db_bufs[0], c0_first)

        has_prev = False
        prev_chunk = 0
        prev_qt = 0
        prev_qs = 0
        prev_sc_idx = 0

        for chunk_idx in range(n_c):
            db_sb = db_bufs[chunk_idx % 2]
            for qt_idx in range(n_qt):
                q0 = qt_idx * Q_TILE
                qs = min(Q_TILE, Q - q0)
                cur_sc_idx = (chunk_idx * n_qt + qt_idx) % 2

                # 1. DMA queue: prefetch next chunk into the inactive db buffer.
                if qt_idx == 0 and chunk_idx + 1 < n_c:
                    c0_next = g * S + (pid * n_c + chunk_idx + 1) * chunk_w
                    load_chunk(db_bufs[(chunk_idx + 1) % 2], c0_next)

                # 2. VectorE queue: select top-kc from the already-ready previous score tile.
                if has_prev:
                    _select_top_k(
                        sc_bufs[prev_sc_idx], prev_qs, chunk_w,
                        cand_v, cand_i, prev_chunk * kc, c_rounds, dst_qt=prev_qt,
                    )

                # 3. TensorE + ScalarE queues: score the current tile into sc_bufs[cur_sc_idx].
                score_tile(db_sb, sc_bufs[cur_sc_idx], q0, qs)

                has_prev = True
                prev_chunk = chunk_idx
                prev_qt = qt_idx
                prev_qs = qs
                prev_sc_idx = cur_sc_idx

        # Epilog: select top-kc from the final score tile of segment g.
        if has_prev:
            _select_top_k(
                sc_bufs[prev_sc_idx], prev_qs, chunk_w,
                cand_v, cand_i, prev_chunk * kc, c_rounds, dst_qt=prev_qt,
            )

        for qt_idx in range(n_qt):
            q0 = qt_idx * Q_TILE
            qs = min(Q_TILE, Q - q0)
            fin_v = nl.ndarray((Q_TILE, k8 + 1), dtype=nl.float32, buffer=nl.sbuf)
            # kc-th best score of each chunk, before the merge below overwrites cand_v.
            nisa.tensor_reduce(dst=fin_v[0:qs, k8:k8 + 1], op=nl.maximum,
                               data=cand_v[0:qs, qt_idx, kc - 1:n_cand:kc], axis=(1,), keepdims=True)
            fin_col = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
            _select_top_k(
                cand_v[0:qs, qt_idx, 0:n_cand], qs, n_cand,
                fin_v, fin_col, 0, n_rounds,
            )
            fin_pos = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.nc_n_gather(dst=fin_pos[0:qs, 0:k8], data=cand_i[0:qs, qt_idx, 0:n_cand],
                             indices=fin_col[0:qs, 0:k8])
            fin_off = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
            if use_shift_off:
                nisa.tensor_scalar(
                    dst=fin_off[0:qs, 0:k8],
                    data=fin_col[0:qs, 0:k8],
                    op0=nl.right_shift, operand0=kc_shift,
                    op1=nl.left_shift, operand1=cw_shift,
                    engine=nisa.engine.vector,
                )
            else:
                nisa.nc_n_gather(dst=fin_off[0:qs, 0:k8], data=chunk_off[0:qs, 0:n_cand],
                                 indices=fin_col[0:qs, 0:k8])
            fin_id = nl.ndarray((Q_TILE, k8), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=fin_id[0:qs, 0:k8], data1=fin_pos[0:qs, 0:k8],
                               data2=fin_off[0:qs, 0:k8], op=nl.add)
            row0 = (g * n_prog + pid) * Q + q0
            nisa.dma_copy(dst=out_vals[nl.ds(row0, qs), 0:k8 + 1], src=fin_v[0:qs, 0:k8 + 1],
                          dge_mode=nisa.dge_mode.hwdge)  # dma-lint: allowed
            nisa.dma_copy(dst=out_ids[nl.ds(row0, qs), 0:k8], src=fin_id[0:qs, 0:k8],
                          dge_mode=nisa.dge_mode.hwdge)  # dma-lint: allowed

    return out_vals, out_ids


IVF_BLOCK = 512     # vectors per inverted-list block (one PSUM bank)


def ivf_split(d):
    """(n_full, tail): the [d, WB] segment is n_full 128-row tiles plus tail rows."""
    return d // P_MAX, d % P_MAX


def ivf_sbuf_bytes_per_partition(d, n_s, k8, itemsize, n_b=1, use_dma_transpose=None):
    """Upper bound on the per-partition SBUF bytes ivf_scan_kernel allocates for
    n_s slots per program of n_b contiguous blocks each."""
    n_full, tail = ivf_split(d)
    n_k = n_full + (1 if tail else 0)
    WB = n_b * IVF_BLOCK
    if use_dma_transpose is None:
        use_dma_transpose = (itemsize == 2)
    return (
        (2 if use_dma_transpose else 1) * n_s * 4   # slot query rows (int32 + uint32)
        + n_s * 4                                   # slot segment indices (1 partition)
        + 2 * n_s * k8 * 4                          # results of every slot (scores, ids)
        + (0 if use_dma_transpose else 2 * d * itemsize)  # gathered queries (fp32 only)
        + 2 * n_k * Q_TILE * itemsize               # transposed queries, double buffered
        + (2 * n_full * WB * itemsize if n_full else 0)   # segment main part, double buffered
        + (2 * WB * itemsize if tail else 0)              # segment tail part, double buffered
        + 2 * WB * 4                                # scores, double buffered
    )


@nki.jit
def ivf_scan_kernel(q, db_main, db_tail, slot_seg, slot_q, k8=16, d=0):  # dma-lint: budget=1024
    """
    Scan contiguous multi-block inverted-list segments for the queries that
    probe them.

    Each slot pairs one segment of ``n_b`` contiguous ``IVF_BLOCK``-vector
    blocks (``WB = n_b * IVF_BLOCK``) with up to 128 queries and returns each
    query's top ``k8`` over all ``WB`` vectors. Segments are stored
    partition-major so an entire multi-block segment loads in at most two
    hardware-DGE scalar-indirect DMAs (1 for ``db_main``, 1 for ``db_tail``):
        db_main[s, p, k*WB + j] = seg_t[s, k*128 + p, j]        (k < n_full)
        db_tail[s, p, j]        = seg_t[s, n_full*128 + p, j]   (p < tail)
    A part with no rows (n_full = 0 or tail = 0) is a small unused tensor.

    Level-1 entitlement (trn2-lnc2: P_bf16=158 TFLOP/s, BW=640..716 GB/s;
    d=770 bf16, n_slots=512 (n_s=256/core), n_b=2 (WB=1024), k8=16):
      Q table (512 slots, split /2 across LNC=2 cores):
        q gather   (dma_transpose): 512 x 229 KB = 117.4 MB (padded d_q=896)
        db_main    (hwdge)        : 512 x 1.57 MB = 805.3 MB (12 KiB rows)
        db_tail    (hwdge)        : 512 x 4 KB    =   2.1 MB (2 KiB rows)
        tables/out                : 8.6 MB
        Total Q                   : 933.4 MB -> T_hbm = 1.30..1.46 ms
      W = 512 x 2 x 128 x 770 x 1024 = 103.3 GFLOP -> T_te = 0.65 ms (HBM-bound).
      Optimizations over baseline (2,309 DMAs, 1,792 PE transposes/core):
        * Contiguous n_b-block segments cut block DMAs by n_b x (up to 4x).
        * Indirect ``dma_transpose`` (swdge, bf16) eliminates all PE transposes,
          PSUM copies, and ``qg_b`` buffers.
        * k-outer across n_b PSUM banks reuses each stationary query tile across
          all n_b blocks; 3-stage pipelining overlaps DMA, TE/SE, and VE;
          ``nc_find_index8`` drops full-tile SBUF writeback on the final round.

    Args:
        q:        [nq, d_q] @ HBM, queries row-major with metric rows (bfloat16
                  or float32). For bfloat16, padding d_q to ceil(d/128)*128
                  enables single-DMA indirect ``dma_transpose`` with zero PE
                  transposes.
        db_main:  [n_segs, 128, n_full * WB] @ HBM (same dtype as q)
        db_tail:  [n_segs, tail, WB] @ HBM (same dtype as q)
        slot_seg: [n_slots, 1] int32 @ HBM, segment index for each slot
        slot_q:   [n_slots * 128, 1] int32 @ HBM, query row for each slot row
                  (pad rows must hold a valid clamped row index such as 0)
        k8:       results per slot row; positive multiple of 8, <= WB
        d:        logical vector dimension (including metric rows); 0 means
                  ``q.shape[1]``

    Returns (P = number of programs; slots split evenly over them):
        vals: [n_slots * 128, k8] float32 @ HBM, best scores, descending
        ids:  [n_slots * 128, k8] uint32 @ HBM, column within the segment (0..WB-1)
    """
    _, q_d = q.shape
    d = d if d else q_d
    n_slots = slot_seg.shape[0]
    W = IVF_BLOCK
    n_full, tail = ivf_split(d)
    n_k = n_full + (1 if tail else 0)
    WB = db_main.shape[2] // n_full if n_full else db_tail.shape[2]
    n_b = WB // W
    kernel_assert(k8 > 0 and k8 % 8 == 0 and k8 <= WB, f"bad k8={k8}")
    kernel_assert(n_b >= 1 and n_b <= PSUM_GROUP and WB == n_b * W and WB <= MAX8_MAX,
                  f"bad blocks per slot {n_b}")
    kernel_assert(slot_q.shape[0] == n_slots * Q_TILE, "slot_q must have 128 rows per slot")
    if n_full:
        kernel_assert(db_main.shape[1] == P_MAX and db_main.shape[2] == n_full * WB,
                      "db_main does not match d and WB")
    if tail:
        kernel_assert(db_tail.shape[1] == tail and db_tail.shape[2] == WB,
                      "db_tail does not match d and WB")
    n_prog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if n_prog > 1 else 0
    kernel_assert(n_slots % n_prog == 0, f"{n_slots} slots do not split over {n_prog} programs")
    n_s = n_slots // n_prog
    n_rounds = k8 // 8
    itemsize = 4 if q.dtype == nl.float32 else 2
    use_dma_tr = (itemsize == 2 and q_d == n_k * P_MAX)
    need = ivf_sbuf_bytes_per_partition(d, n_s, k8, itemsize, n_b, use_dma_transpose=use_dma_tr)
    kernel_assert(need <= nl.tile_size.sbuf_fmax_bytes,
                  f"needs {need} SBUF bytes per partition, have {nl.tile_size.sbuf_fmax_bytes}")

    out_buf = nl.shared_hbm if n_prog > 1 else nl.hbm  # hbm-lint: allowed
    out_vals = nl.ndarray((n_slots * Q_TILE, k8), dtype=nl.float32, buffer=out_buf)
    out_ids = nl.ndarray((n_slots * Q_TILE, k8), dtype=nl.uint32, buffer=out_buf)

    # This program's slot tables, loaded once (hardware DGE; static addresses).
    s_base = pid * n_s
    idx_all = nl.ndarray((Q_TILE, n_s), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=idx_all[0:Q_TILE, 0:n_s],
        src=slot_q.ap(pattern=[[1, Q_TILE], [Q_TILE, n_s]], offset=s_base * Q_TILE),
        dge_mode=nisa.dge_mode.hwdge,
    )
    if use_dma_tr:
        idx_u = nl.ndarray((Q_TILE, n_s), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx_u, src=idx_all)
    else:
        idx_u = None

    seg_all = nl.ndarray((1, n_s), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=seg_all[0:1, 0:n_s],
        src=slot_seg.ap(pattern=[[n_s, 1], [1, n_s]], offset=s_base),
        dge_mode=nisa.dge_mode.hwdge,
    )

    # Results of every slot stay in SBUF and leave in two hardware-DGE DMAs at the end.
    fv_all = nl.ndarray((Q_TILE, n_s * k8), dtype=nl.float32, buffer=nl.sbuf)
    fi_all = nl.ndarray((Q_TILE, n_s * k8), dtype=nl.uint32, buffer=nl.sbuf)

    # Double buffers for 3-stage software pipelining across slots.
    qg_b = None if use_dma_tr else [nl.ndarray((Q_TILE, d), dtype=q.dtype, buffer=nl.sbuf) for _ in range(2)]
    qt_b = [nl.ndarray((P_MAX, n_k, Q_TILE), dtype=q.dtype, buffer=nl.sbuf) for _ in range(2)]
    dm_b = ([nl.ndarray((P_MAX, n_full * WB), dtype=db_main.dtype, buffer=nl.sbuf) for _ in range(2)]
            if n_full else None)
    dt_b = ([nl.ndarray((tail, WB), dtype=db_tail.dtype, buffer=nl.sbuf) for _ in range(2)]
            if tail else None)
    sc_b = [nl.ndarray((Q_TILE, WB), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]

    def load_slot(slot_i, buf_idx):
        if use_dma_tr:
            nisa.dma_transpose(
                dst=qt_b[buf_idx].reshape((P_MAX, 1, n_k, Q_TILE)),
                src=q.ap(
                    pattern=[[q_d, Q_TILE], [1, 1], [P_MAX, n_k], [1, P_MAX]],
                    offset=0,
                    vector_offset=idx_u[0:Q_TILE, slot_i:slot_i + 1],
                    indirect_dim=0,
                ),
                axes=(3, 1, 2, 0),
                dge_mode=nisa.dge_mode.swdge,
            )  # dma-lint: allowed
        else:
            nisa.dma_copy(
                dst=qg_b[buf_idx][0:Q_TILE, 0:d],
                src=q.ap(
                    pattern=[[q_d, Q_TILE], [1, d]],
                    vector_offset=idx_all[0:Q_TILE, slot_i:slot_i + 1],
                    indirect_dim=0,
                ),
            )  # dma-lint: allowed
        if n_full:
            nisa.dma_copy(
                dst=dm_b[buf_idx][0:P_MAX, 0:n_full * WB],
                src=db_main.ap(
                    pattern=[[n_full * WB, P_MAX], [1, n_full * WB]],
                    offset=0,
                    scalar_offset=seg_all[0:1, slot_i:slot_i + 1],
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )  # dma-lint: allowed
        if tail:
            nisa.dma_copy(
                dst=dt_b[buf_idx][0:tail, 0:WB],
                src=db_tail.ap(
                    pattern=[[WB, tail], [1, WB]],
                    offset=0,
                    scalar_offset=seg_all[0:1, slot_i:slot_i + 1],
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )  # dma-lint: allowed

    def score_slot(buf_idx):
        qt = qt_b[buf_idx]
        sc = sc_b[buf_idx]
        if not use_dma_tr:
            qg = qg_b[buf_idx]
            for k_idx in range(n_k):
                k0 = k_idx * P_MAX
                kd = min(P_MAX, d - k0)
                tp = nl.ndarray((P_MAX, Q_TILE), dtype=q.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:kd, 0:Q_TILE], data=qg[0:Q_TILE, k0:k0 + kd])
                # Drain PSUM on ScalarE to keep VectorE free for top-k selection.
                nisa.activation(dst=qt[0:kd, k_idx, 0:Q_TILE], data=tp[0:kd, 0:Q_TILE], op=nl.copy)

        # k-outer across all n_b (<= 4) PSUM banks: each stationary query tile
        # loads into the PE once per K-tile and scores all n_b blocks.
        ps_grp = [nl.ndarray((Q_TILE, W), dtype=nl.float32, buffer=nl.psum) for _ in range(n_b)]
        if n_full:
            dm = dm_b[buf_idx]
            for k_idx in range(n_full):
                st = qt[0:P_MAX, k_idx, 0:Q_TILE]
                base = k_idx * WB
                for blk in range(n_b):
                    nisa.nc_matmul(
                        dst=ps_grp[blk][0:Q_TILE, 0:W],
                        stationary=st,
                        moving=dm[0:P_MAX, base + blk * W:base + (blk + 1) * W],
                        accumulate=(k_idx > 0),
                    )
        if tail:
            dtl = dt_b[buf_idx]
            st = qt[0:tail, n_full, 0:Q_TILE]
            for blk in range(n_b):
                nisa.nc_matmul(
                    dst=ps_grp[blk][0:Q_TILE, 0:W],
                    stationary=st,
                    moving=dtl[0:tail, blk * W:(blk + 1) * W],
                    accumulate=(n_full > 0),
                )
        for blk in range(n_b):
            nisa.activation(
                dst=sc[0:Q_TILE, blk * W:(blk + 1) * W],
                data=ps_grp[blk][0:Q_TILE, 0:W],
                op=nl.copy,
            )

    # Prolog: prefetch slot 0.
    load_slot(0, 0)

    for i in range(n_s):
        b = i % 2
        # 1. DMA queue: prefetch slot i+1 into the inactive buffer.
        if i + 1 < n_s:
            load_slot(i + 1, 1 - b)
        # 2. VectorE queue: select top-k8 from slot i-1 while slot i scores.
        if i > 0:
            _select_top_k(sc_b[1 - b], Q_TILE, WB, fv_all, fi_all, (i - 1) * k8, n_rounds)
        # 3. TensorE + ScalarE queues: score slot i.
        score_slot(b)

    # Epilog: select top-k8 from the final slot.
    _select_top_k(sc_b[(n_s - 1) % 2], Q_TILE, WB, fv_all, fi_all, (n_s - 1) * k8, n_rounds)

    # out[(s_base + i)*128 + p, j] = f_all[p, i*k8 + j]
    pat = [[k8, Q_TILE], [Q_TILE * k8, n_s], [1, k8]]
    nisa.dma_copy(dst=out_vals.ap(pattern=pat, offset=s_base * Q_TILE * k8),
                  src=fv_all[0:Q_TILE, 0:n_s * k8], dge_mode=nisa.dge_mode.hwdge)
    nisa.dma_copy(dst=out_ids.ap(pattern=pat, offset=s_base * Q_TILE * k8),
                  src=fi_all[0:Q_TILE, 0:n_s * k8], dge_mode=nisa.dge_mode.hwdge)

    return out_vals, out_ids
