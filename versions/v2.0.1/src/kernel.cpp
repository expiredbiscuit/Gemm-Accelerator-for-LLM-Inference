/* kernel.cpp — YOUR U50 GEMM kernel. This file is what you build into the .xclbin you submit.
 *
 * THE HARDWARE CONTRACT (the grader's host calls exactly this — do not change it):
 *
 *   extern "C" void gemm(const float *A, const float *B, float *C, int M, int K, int N);
 *
 *   C[M*N] = A[M*K] · B[K*N]     row-major, float32, contiguous
 *   - top function name   : gemm
 *   - argument order      : A, B, C, M, K, N   (A,B,C are m_axi pointers; M,K,N scalars)
 *   - dims arrive at runtime; one bitstream must handle every shape the grader runs:
 *       (M,K) in { (288,288), (768,288), (288,768), (32000,288) } at N = 1 and N = 32,
 *       plus the square case M = K = N = 768
 *     so K can be up to 768, M up to 32000, and N up to 768 (any N >= 1 must work).
 *
 * DESIGN (v2.0) — a 1-D systolic chain of processing elements:
 *   - B is processed in column tiles of NT = 64. Within a tile, output columns come in groups
 *     of CL = 32 (S groups per tile); PE p owns lanes p*CPE .. p*CPE+CPE-1 of every group.
 *   - Each PE keeps its own slice of the B tile in local memory. B pieces enter at PE 0 and
 *     are forwarded PE to PE; each PE keeps the columns it owns.
 *   - A (contiguous M*K floats) is streamed once per tile as 16-float (512-bit) beats, grouped
 *     into blocks of RB = 16 rows and replayed in (kb, row, group) order by feed_A. Each beat
 *     enters PE 0 and is forwarded PE to PE through depth-2 FIFOs: no broadcast, no shared
 *     memories, no chip-wide stall signal.
 *   - Each PE does 16 x CPE multiply-adds per cycle. The (kb, row, group) order reuses each
 *     accumulator only every RB*S >= 16 cycles, so the float-add latency never stalls II=1.
 *   - Each PE sends finished outputs to its own FIFO; collect gathers one value per lane and
 *     write_C stores them (N=1 packs each 16-row block into one 512-bit write).
 *   Fast path needs K % 16 == 0 and K <= 768 (true for every graded shape); anything else
 *   falls back to the simple loop at the bottom.
 */
#include <hls_stream.h>
#include <hls_streamofblocks.h>
#include <hls_vector.h>

constexpr int W = 16;                     // floats per 512-bit beat = k-lanes
constexpr int NPE = 16;                   // processing elements in the chain
constexpr int CPE = 2;                    // output columns (lanes) per PE
constexpr int CL = NPE * CPE;             // column lanes (output columns per cycle)
constexpr int HPG = CL / W;               // 16-float pieces per column group
constexpr int RB = 16;                    // rows of A per block
constexpr int NT = 64;                    // columns of B per tile
constexpr int SMAX = NT / CL;             // max column groups per tile
constexpr int KMAX = 768;
constexpr int KBMAX = KMAX / W;           // max A beats per row
constexpr int BT_DEPTH = KBMAX * SMAX;    // depth of each PE's B banks
static_assert(RB == W, "write_C packs one 16-row block of N=1 outputs into one beat");
static_assert(CL % W == 0 && NT % CL == 0, "column groups are whole 16-float pieces");
// Depth of each PE's output FIFO. Any depth is deadlock-free (a PE only blocks on a full output
// FIFO after forwarding every beat the PEs behind it need), but a PE runs ahead of later PEs by
// the chain skew, so one block's outputs (RB*SMAX) plus that skew avoids stalls.
constexpr int OUT_DEPTH = 64;

typedef hls::vector<float, W> vec16;
typedef hls::vector<float, CPE> vecp;     // one PE's outputs for one (row, group)
typedef hls::vector<float, CL> vecc;      // one column group of outputs
typedef vec16 ablk_t[RB * KBMAX];         // one block of RB rows of A, row-major beats

// ---- B pieces ----------------------------------------------------------------------------
// N == 1: piece kb = B[kb*16 .. kb*16+15] (16 rows of the single column); otherwise piece
// (k, q) = B[k][j0 + q*16 .. +15] for q < ceil(nt/16), k-major.
static void load_B_read(const float *B, hls::stream<vec16> &ps, int K, int N, int j0, int nt) {
    const int Q = (nt + W - 1) / W;
    if (N == 1) {
    load_b_read_n1:
        for (int kb = 0; kb < K / W; kb++) {
#pragma HLS PIPELINE II=1
            vec16 v;
            for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
                v[u] = B[kb * W + u];
            }
            ps.write(v);
        }
    } else if (N % W == 0) {
        // each piece is one aligned 512-bit beat
        const int NB = N / W, jb0 = j0 / W;
        int k = 0, q = 0;
    load_b_read_aligned:
        for (int t = 0; t < K * Q; t++) {
#pragma HLS PIPELINE II=1
            vec16 v;
            for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                v[c] = B[((long)k * NB + jb0 + q) * W + c];
            }
            ps.write(v);
            if (++q == Q) { q = 0; k++; }
        }
    } else {
        // general N (not graded): assemble each piece from single reads
        int k = 0, q = 0;
    load_b_read_general:
        for (int t = 0; t < K * Q; t++) {
#pragma HLS PIPELINE
            vec16 v;
            for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                const int j = q * W + c;
                v[c] = (j < nt) ? B[(long)k * N + j0 + j] : 0.0f;
            }
            ps.write(v);
            if (++q == Q) { q = 0; k++; }
        }
    }
}

// ---- A path ------------------------------------------------------------------------------
// One long sequential read of all of A: M*K/16 beats.
static void read_A(const float *A, hls::stream<vec16> &as, int nbeats) {
read_a:
    for (int b = 0; b < nbeats; b++) {
#pragma HLS PIPELINE II=1
        vec16 v;
        for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
            v[u] = A[(long)b * W + u];
        }
        as.write(v);
    }
}

// Group the beat stream into double-buffered blocks of RB rows (last block may be partial;
// its unused rows hold stale data whose outputs write_C discards).
static void pack_A(hls::stream<vec16> &as, hls::stream_of_blocks<ablk_t> &ab, int M, int KB, int nblk) {
pack_blocks:
    for (int blk = 0; blk < nblk; blk++) {
        hls::write_lock<ablk_t> buf(ab);
        const int rows = (M - blk * RB < RB) ? M - blk * RB : RB;
    pack_beats:
        for (int b = 0; b < rows * KB; b++) {
#pragma HLS PIPELINE II=1
            buf[b] = as.read();
        }
    }
}

// Replay each block in the (kb, row, group) order the PEs consume: one beat per PE iteration.
static void feed_A(hls::stream_of_blocks<ablk_t> &ab, hls::stream<vec16> &aout, int KB, int S, int nblk) {
feed_blocks:
    for (int blk = 0; blk < nblk; blk++) {
        hls::read_lock<ablk_t> a(ab);
        int r = 0, s = 0, kb = 0, aidx = 0;
    feed_beats:
        for (int t = 0; t < KB * RB * S; t++) {
#pragma HLS PIPELINE II=1
            aout.write(a[aidx]);
            if (s < S - 1) {
                s++;
            } else if (r < RB - 1) {
                s = 0; r++; aidx += KB;
            } else {
                s = 0; r = 0; kb++; aidx = kb;
            }
        }
    }
}

// ---- processing element ------------------------------------------------------------------
static float tree_sum16(const float p[W]) {
#pragma HLS INLINE
    float s8[8], s4[4], s2[2];
    for (int i = 0; i < 8; i++) s8[i] = p[2 * i] + p[2 * i + 1];
    for (int i = 0; i < 4; i++) s4[i] = s8[2 * i] + s8[2 * i + 1];
    for (int i = 0; i < 2; i++) s2[i] = s4[2 * i] + s4[2 * i + 1];
    return s2[0] + s2[1];
}

// PE p: Bp[u][c][kb*S + s] = B[kb*16 + u][j0 + s*CL + p*CPE + c]. Forwards every B piece and
// every A beat to the next PE, and emits one vecp per (row, group) during the last kb step.
static void pe(int p, hls::stream<vec16> &bin, hls::stream<vec16> &bout,
               hls::stream<vec16> &ain, hls::stream<vec16> &aout, hls::stream<vecp> &cout,
               int K, int N, int nt, int S, int KB, int nblk) {
    float Bp[W][CPE][BT_DEPTH];
#pragma HLS ARRAY_PARTITION variable=Bp dim=1 complete
#pragma HLS ARRAY_PARTITION variable=Bp dim=2 complete
#pragma HLS BIND_STORAGE variable=Bp type=ram_s2p impl=lutram

    // phase 1: keep this PE's columns of the B tile (columns past nt hold garbage whose
    // outputs write_C discards)
    const bool colmode = (N == 1);
    const int Q = (nt + W - 1) / W;
    const int nb = colmode ? K / W : K * Q;
    int k = 0, q = 0, kbS = 0;
pe_load_b:
    for (int t = 0; t < nb; t++) {
#pragma HLS PIPELINE II=1
        const vec16 v = bin.read();
        bout.write(v);
        const int u0 = k % W;
        const int h = q % HPG;
        const int addr = colmode ? t : kbS + q / HPG;
        for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
            for (int c = 0; c < CPE; c++) {
#pragma HLS UNROLL
                const int lane = p * CPE + c;
                const bool we = colmode ? (lane == 0) : (u == u0 && lane / W == h);
                const float d = colmode ? v[u] : v[lane % W];
                if (we) Bp[u][c][addr] = d;
            }
        }
        if (++q == Q) {
            q = 0;
            if (u0 == W - 1) kbS += S;
            k++;
        }
    }

    // phase 2: multiply-accumulate, free of any other PE's control
    float acc[RB * SMAX][CPE];
#pragma HLS ARRAY_PARTITION variable=acc dim=2 complete
    // bidx = kb*S + s (Bp address), ridx = r*S + s (accumulator)
    int kb = 0, r = 0, s = 0, bidx = 0, ridx = 0;
pe_compute:
    for (int t = 0; t < nblk * KB * RB * S; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter dependent=true distance=16
        const vec16 av = ain.read();
        aout.write(av);
        vecp o;
        for (int c = 0; c < CPE; c++) {
#pragma HLS UNROLL
            float pr[W];
            for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
                pr[u] = av[u] * Bp[u][c][bidx];
            }
            const float v = (kb == 0 ? 0.0f : acc[ridx][c]) + tree_sum16(pr);
            acc[ridx][c] = v;
            o[c] = v;
        }
        if (kb == KB - 1) cout.write(o);

        // advance (s fastest, then r, then kb; kb wraps to the next block)
        if (s < S - 1) {
            s++; bidx++; ridx++;
        } else if (r < RB - 1) {
            s = 0; r++; bidx -= S - 1; ridx++;
        } else {
            s = 0; r = 0; ridx = 0;
            if (kb < KB - 1) { kb++; bidx++; } else { kb = 0; bidx = 0; }
        }
    }
}

// Drain what the last PE forwards (B pieces first, then A beats).
static void sink(hls::stream<vec16> &a, hls::stream<vec16> &b, int na, int nb) {
sink_b:
    for (int t = 0; t < nb; t++) {
#pragma HLS PIPELINE II=1
        b.read();
    }
sink_a:
    for (int t = 0; t < na; t++) {
#pragma HLS PIPELINE II=1
        a.read();
    }
}

// One value per lane from every PE -> one column group of outputs.
static void collect(hls::stream<vecp> outs[NPE], hls::stream<vecc> &cs, int nout) {
collect_out:
    for (int t = 0; t < nout; t++) {
#pragma HLS PIPELINE II=1
        vecc o;
        for (int p = 0; p < NPE; p++) {
#pragma HLS UNROLL
            const vecp v = outs[p].read();
            for (int c = 0; c < CPE; c++) {
#pragma HLS UNROLL
                o[p * CPE + c] = v[c];
            }
        }
        cs.write(o);
    }
}

// ---- C writes ----------------------------------------------------------------------------
static void write_C(hls::stream<vecc> &cs, float *C, int M, int N, int j0, int nt, int S, int nblk) {
    if (N == 1) {
        // C is M contiguous floats: shift each block's 16 row outputs into one 512-bit beat
        // (RB == W, so one block of rows is exactly one beat of C)
        const int nfull = M / W;
        if (nfull > 0) {
            vec16 pack;
            int r = 0, blk = 0;
        write_c_n1:
            for (int t = 0; t < nfull * RB; t++) {
#pragma HLS PIPELINE II=1
                const vecc o = cs.read();
                for (int c = 0; c < W - 1; c++) {
#pragma HLS UNROLL
                    pack[c] = pack[c + 1];
                }
                pack[W - 1] = o[0];
                if (r == W - 1) {
                    for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                        C[(long)blk * W + c] = pack[c];
                    }
                    r = 0;
                    blk++;
                } else {
                    r++;
                }
            }
        }
        // partial last block (M % 16 rows; none of the graded shapes): one float per row
    write_c_n1_tail:
        for (int t = 0; t < (nblk - nfull) * RB; t++) {
#pragma HLS PIPELINE II=1
            const vecc o = cs.read();
            const int row = nfull * W + t;
            if (row < M) C[row] = o[0];
        }
    } else if (N % W == 0) {
        // aligned: one 16-float piece (512 bits) per cycle, HPG pieces per output group
        const int NB = N / W, jb0 = j0 / W;
        int row = 0, s = 0, h = 0;
        vecc o;
    write_c_aligned:
        for (int t = 0; t < nblk * RB * S * HPG; t++) {
#pragma HLS PIPELINE II=1
            if (h == 0) o = cs.read();
            if (row < M && s * CL + h * W < nt) {
                for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                    C[((long)row * NB + jb0 + s * HPG + h) * W + c] = o[h * W + c];
                }
            }
            if (++h == HPG) {
                h = 0;
                if (++s == S) { s = 0; row++; }
            }
        }
    } else {
        // general N (not graded): one float per cycle, valid columns only
        int row = 0, s = 0, c = 0;
        vecc o;
    write_c_general:
        for (int t = 0; t < nblk * RB * S * CL; t++) {
#pragma HLS PIPELINE II=1
            if (c == 0) o = cs.read();
            const int col = s * CL + c;
            if (row < M && col < nt) C[(long)row * N + j0 + col] = o[c];
            if (++c == CL) {
                c = 0;
                if (++s == S) { s = 0; row++; }
            }
        }
    }
}

// One column tile: B pieces and A beats flow down the PE chain; outputs are collected and
// written. Everything runs concurrently, decoupled by FIFOs.
static void run_tile(const float *A, const float *B, float *C, int M, int K, int N, int j0,
                     int nt, int S, int KB, int nblk, int nbeats, int na, int nb, int nout) {
#pragma HLS DATAFLOW
    hls::stream<vec16> bchain[NPE + 1];
#pragma HLS STREAM variable=bchain depth=4
    hls::stream<vec16> achain[NPE + 1];
#pragma HLS STREAM variable=achain depth=2
    hls::stream<vecp> outs[NPE];
#pragma HLS STREAM variable=outs depth=OUT_DEPTH
    hls::stream<vec16> as("as");
#pragma HLS STREAM variable=as depth=64
    hls::stream_of_blocks<ablk_t> ab;
    hls::stream<vecc> cs("cs");
#pragma HLS STREAM variable=cs depth=64

    load_B_read(B, bchain[0], K, N, j0, nt);
    read_A(A, as, nbeats);
    pack_A(as, ab, M, KB, nblk);
    feed_A(ab, achain[0], KB, S, nblk);
pe_chain:
    for (int p = 0; p < NPE; p++) {
#pragma HLS UNROLL
        pe(p, bchain[p], bchain[p + 1], achain[p], achain[p + 1], outs[p], K, N, nt, S, KB, nblk);
    }
    sink(achain[NPE], bchain[NPE], na, nb);
    collect(outs, cs, nout);
    write_C(cs, C, M, N, j0, nt, S, nblk);
}

extern "C" void gemm(const float *A, const float *B, float *C, int M, int K, int N) {
    // depth= only sizes cosim's memory models and must EQUAL COSIM_{A,B,C}_ELEMS in
    // kernel_tb.cpp (cosim copies exactly `depth` elements per call). No effect on hw.
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 depth=6144 max_widen_bitwidth=512 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=B offset=slave bundle=gmem1 depth=11520 max_widen_bitwidth=512 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2 depth=4096 max_widen_bitwidth=512 max_write_burst_length=64 num_write_outstanding=16
#pragma HLS INTERFACE s_axilite port=M
#pragma HLS INTERFACE s_axilite port=K
#pragma HLS INTERFACE s_axilite port=N
#pragma HLS INTERFACE s_axilite port=return

    if (M <= 0 || N <= 0) return;

    if (K <= 0 || K % W != 0 || K > KMAX) {
        // fallback for shapes the fast path doesn't cover (none of the graded ones)
    fallback_i:
        for (int i = 0; i < M; i++)
        fallback_j:
            for (int j = 0; j < N; j++) {
                float acc = 0.0f;
            fallback_k:
                for (int k = 0; k < K; k++)
                    acc += A[(long)i * K + k] * B[(long)k * N + j];
                C[(long)i * N + j] = acc;
            }
        return;
    }

    const int KB = K / W;
    const int nblk = (M + RB - 1) / RB;
    const int nbeats = M * KB;
col_tiles:
    for (int j0 = 0; j0 < N; j0 += NT) {
        const int nt = (N - j0 < NT) ? N - j0 : NT;
        const int S = (nt + CL - 1) / CL;
        const int na = nblk * KB * RB * S;                       // A beats through the chain
        const int nb = (N == 1) ? KB : K * ((nt + W - 1) / W);   // B pieces through the chain
        const int nout = nblk * RB * S;                          // output groups
        run_tile(A, B, C, M, K, N, j0, nt, S, KB, nblk, nbeats, na, nb, nout);
    }
}
