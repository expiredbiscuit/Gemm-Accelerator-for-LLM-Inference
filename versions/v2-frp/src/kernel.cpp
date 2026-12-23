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
 * DESIGN — one engine for every shape:
 *   - B is processed in column tiles of NT = 64. Each tile (K x 64) is loaded on-chip into
 *     Bt: 16 k-banks, each holding 512-bit words of 16 columns, so a 16x16 piece is
 *     readable per cycle.
 *   - A (contiguous M*K floats) is streamed once per column tile as 16-float (512-bit) beats,
 *     grouped into blocks of RB = 16 rows and reordered (ping-pong) for compute.
 *   - compute does 16 k-lanes x 16 column-lanes = 256 multiply-adds per cycle. Loop order is
 *     (kb, row, column group), so each accumulator is reused only every RB*S >= 16 cycles and
 *     the float-add latency never stalls the II=1 pipeline.
 *   - S = column groups in the tile = cycles spent per A beat: N=1 -> 1 (memory-bound),
 *     N=32 -> 2, N>=64 -> 4 (compute-bound).
 *   - C: N=1 packs each 16-row block into one 512-bit write; N%16==0 writes 512-bit pieces.
 *   Fast path needs K % 16 == 0 and K <= 768 (true for every graded shape); anything else
 *   falls back to the simple loop at the bottom.
 */
#include <hls_stream.h>
#include <hls_vector.h>

constexpr int W = 16;                     // floats per 512-bit beat = k-lanes = column lanes
constexpr int RB = 16;                    // rows of A per block
constexpr int NT = 64;                    // columns of B per tile
constexpr int SMAX = NT / W;              // max column groups per tile
constexpr int KMAX = 768;
constexpr int KBMAX = KMAX / W;           // max A beats per row
constexpr int BT_DEPTH = KBMAX * SMAX;    // depth of each Bt bank
static_assert(RB == W, "write_C packs one 16-row block of N=1 outputs into one beat");

typedef hls::vector<float, W> vec16;

// ---- B tile: Bt[u][kb*S + s][c] = B[kb*16 + u][j0 + s*16 + c] ------------------------------
// Each write is one whole 512-bit word into one of 16 banks; columns past nt hold garbage
// whose outputs write_C discards.
static void load_B(const float *B, vec16 Bt[W][BT_DEPTH], int K, int N, int j0, int nt, int S) {
    const int KB = K / W;
    if (N == 1) {
        // B is K contiguous floats: one beat fills column 0 of all 16 banks
    load_b_n1:
        for (int kb = 0; kb < KB; kb++) {
#pragma HLS PIPELINE II=1
            vec16 v;
            for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
                v[u] = B[kb * W + u];
            }
            for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
                vec16 w(0.0f);
                w[0] = v[u];
                Bt[u][kb] = w;
            }
        }
    } else if (N % W == 0) {
        // each tile row is S aligned 16-float pieces: one beat -> one word per cycle
        const int NB = N / W, jb0 = j0 / W;
        int k = 0, sb = 0, kbS = 0;
    load_b_aligned:
        for (int t = 0; t < K * S; t++) {
#pragma HLS PIPELINE II=1
            vec16 v;
            for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                v[c] = B[((long)k * NB + jb0 + sb) * W + c];
            }
            Bt[k % W][kbS + sb] = v;
            if (++sb == S) {
                sb = 0;
                if (k % W == W - 1) kbS += S;
                k++;
            }
        }
    } else {
        // general N (not graded): assemble each word from single reads
        int k = 0, sb = 0, kbS = 0;
    load_b_general:
        for (int t = 0; t < K * S; t++) {
#pragma HLS PIPELINE
            vec16 v;
            for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                const int j = sb * W + c;
                v[c] = (j < nt) ? B[(long)k * N + j0 + j] : 0.0f;
            }
            Bt[k % W][kbS + sb] = v;
            if (++sb == S) {
                sb = 0;
                if (k % W == W - 1) kbS += S;
                k++;
            }
        }
    }
}

// ---- dataflow stages ---------------------------------------------------------------------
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

// Reorder A beats from row-major (r, kb) to the (kb, r) order compute consumes, one block of
// RB rows at a time. Manual ping-pong: step b fills block b while draining block b-1, so
// compute can read a plain stream (needed for its free-running pipeline). The last block may
// be partial; its unused rows hold stale data whose outputs write_C discards.
static void reorder_A(hls::stream<vec16> &as, hls::stream<vec16> &ao, int M, int KB, int nblk) {
    vec16 buf[2][RB * KBMAX];
#pragma HLS ARRAY_PARTITION variable=buf dim=1 complete
#pragma HLS DEPENDENCE variable=buf type=inter false
#pragma HLS DEPENDENCE variable=buf type=intra false
    const int per = RB * KB;
    int step = 0, i = 0, r = 0, kb = 0, wsel = 0;
    int nfill = ((M < RB) ? M : RB) * KB;
reorder_a:
    for (int t = 0; t < (nblk + 1) * per; t++) {
#pragma HLS PIPELINE II=1
        if (i < nfill) buf[wsel][i] = as.read();
        if (step > 0) ao.write(buf[1 - wsel][r * KB + kb]);
        if (r == RB - 1) { r = 0; kb++; } else { r++; }
        if (++i == per) {
            i = 0; r = 0; kb = 0; wsel = 1 - wsel; step++;
            const int left = M - step * RB;
            nfill = (step >= nblk) ? 0 : ((left < RB) ? left : RB) * KB;
        }
    }
}

static float tree_sum16(const float p[W]) {
#pragma HLS INLINE
    float s8[8], s4[4], s2[2];
    for (int i = 0; i < 8; i++) s8[i] = p[2 * i] + p[2 * i + 1];
    for (int i = 0; i < 4; i++) s4[i] = s8[2 * i] + s8[2 * i + 1];
    for (int i = 0; i < 2; i++) s2[i] = s4[2 * i] + s4[2 * i + 1];
    return s2[0] + s2[1];
}

// 16x16 MACs per cycle, free-running over all blocks. Takes one A beat per S iterations in
// (kb, r) order and emits one vec16 of finished outputs per (row, column group) during the
// last kb step, in (row, group) order.
static void compute(hls::stream<vec16> &ao, const vec16 Bt[W][BT_DEPTH],
                    hls::stream<vec16> &cs, int KB, int S, int nblk) {
    float acc[RB * SMAX][W];
#pragma HLS ARRAY_PARTITION variable=acc dim=2 complete
    vec16 av;
    // bidx = kb*S + s (Bt address), ridx = r*S + s (accumulator)
    int kb = 0, r = 0, s = 0, bidx = 0, ridx = 0;
compute_beats:
    for (int t = 0; t < nblk * KB * RB * S; t++) {
#pragma HLS PIPELINE II=1 style=frp
#pragma HLS DEPENDENCE variable=acc type=inter dependent=true distance=16
        if (s == 0) av = ao.read();
        vec16 bw[W];
        for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
            bw[u] = Bt[u][bidx];
        }
        vec16 o;
        for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
            float p[W];
            for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
                p[u] = av[u] * bw[u][c];
            }
            const float v = (kb == 0 ? 0.0f : acc[ridx][c]) + tree_sum16(p);
            acc[ridx][c] = v;
            o[c] = v;
        }
        if (kb == KB - 1) cs.write(o);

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

static void write_C(hls::stream<vec16> &cs, float *C, int M, int N, int j0, int nt, int S, int nblk) {
    if (N == 1) {
        // C is M contiguous floats: shift each block's 16 row outputs into one beat
        const int nfull = M / W;
        vec16 pack;
        int r = 0, blk = 0;
    write_c_n1:
        for (int t = 0; t < nfull * RB; t++) {
#pragma HLS PIPELINE II=1
            const vec16 o = cs.read();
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
        // partial last block (M % 16 rows; none of the graded shapes)
    write_c_n1_tail:
        for (int t = 0; t < (nblk - nfull) * RB; t++) {
#pragma HLS PIPELINE II=1
            const vec16 o = cs.read();
            const int row = nfull * W + t;
            if (row < M) C[row] = o[0];
        }
    } else if (N % W == 0) {
        // aligned: one full 16-float piece per cycle
        const int NB = N / W, jb0 = j0 / W;
        int row = 0, s = 0;
    write_c_aligned:
        for (int t = 0; t < nblk * RB * S; t++) {
#pragma HLS PIPELINE II=1
            const vec16 o = cs.read();
            if (row < M) {
                for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                    C[((long)row * NB + jb0 + s) * W + c] = o[c];
                }
            }
            if (++s == S) { s = 0; row++; }
        }
    } else {
        // general N (not graded): one float per cycle, valid columns only
        int row = 0, s = 0, c = 0;
        vec16 o;
    write_c_general:
        for (int t = 0; t < nblk * RB * S * W; t++) {
#pragma HLS PIPELINE II=1
            if (c == 0) o = cs.read();
            const int col = s * W + c;
            if (row < M && col < nt) C[(long)row * N + j0 + col] = o[c];
            if (++c == W) {
                c = 0;
                if (++s == S) { s = 0; row++; }
            }
        }
    }
}

// One column tile: stream all of A against the B tile already in Bt.
static void run_tile(const float *A, const vec16 Bt[W][BT_DEPTH], float *C,
                     int M, int N, int j0, int nt, int S, int KB, int nblk, int nbeats) {
#pragma HLS DATAFLOW disable_start_propagation
    hls::stream<vec16> as("as");
#pragma HLS STREAM variable=as depth=64
    hls::stream<vec16> ao("ao");
#pragma HLS STREAM variable=ao depth=16
    hls::stream<vec16> cs("cs");
#pragma HLS STREAM variable=cs depth=64

    read_A(A, as, nbeats);
    reorder_A(as, ao, M, KB, nblk);
    compute(ao, Bt, cs, KB, S, nblk);
    write_C(cs, C, M, N, j0, nt, S, nblk);
}

extern "C" void gemm(const float *A, const float *B, float *C, int M, int K, int N) {
    // depth= only sizes cosim's memory models and must EQUAL COSIM_{A,B,C}_ELEMS in
    // kernel_tb.cpp (cosim copies exactly `depth` elements per call). No effect on hw.
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 depth=6144 max_widen_bitwidth=512 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=B offset=slave bundle=gmem1 depth=11520 max_widen_bitwidth=512 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2 depth=256 max_widen_bitwidth=512 max_write_burst_length=64 num_write_outstanding=16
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

    vec16 Bt[W][BT_DEPTH];
#pragma HLS ARRAY_PARTITION variable=Bt dim=1 complete

    const int KB = K / W;
    const int nblk = (M + RB - 1) / RB;
    const int nbeats = M * KB;
col_tiles:
    for (int j0 = 0; j0 < N; j0 += NT) {
        const int nt = (N - j0 < NT) ? N - j0 : NT;
        const int S = (nt + W - 1) / W;
        load_B(B, Bt, K, N, j0, nt, S);
        run_tile(A, Bt, C, M, N, j0, nt, S, KB, nblk, nbeats);
    }
}
