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
 * DESIGN (v2.1) — a 1-D systolic chain of processing elements, block floating point:
 *   - B is processed in column tiles of NT = 128. Within a tile, output columns come in groups
 *     of CL = 64 (S groups per tile); PE p owns lanes p*CPE .. p*CPE+CPE-1 of every group.
 *   - Block floating point: every group of 16 values along K (one A beat; 16 rows of one B
 *     column) shares the exponent of its largest element, and the values become integer
 *     mantissas aligned to it (A: 25-bit signed, B: 34-bit signed). A is aligned once per beat
 *     in pack_A, B once per tile in align_B, so the alignment shifters are not per PE.
 *   - Each PE multiplies 16 A mantissas by its columns' 16 B mantissas exactly in integers
 *     (two DSPs per 25x34 product), converts the exact sum to float once, scales it by
 *     2^(eA + eB - SCALE_BIAS) and adds it to a float32 accumulator. Error per group ~2^-24
 *     of its largest A value (about float32); any input range is safe because exponents are
 *     kept per group.
 *   - B pieces and A beats enter at PE 0 and are forwarded PE to PE through small FIFOs: no
 *     broadcast, no shared memories, no chip-wide stall signal.
 *   - The (kb, row, group) order reuses each accumulator only every RB*S >= 16 cycles, so the
 *     float-add latency never stalls II=1.
 *   - Each PE sends finished outputs to its own FIFO; collect gathers one value per lane and
 *     write_C stores them (N=1 packs each 16-row block into one 512-bit write).
 *   Fast path needs K % 16 == 0 and K <= 768 (true for every graded shape); anything else
 *   falls back to the simple loop at the bottom.
 */
#include <ap_int.h>
#include <hls_stream.h>
#include <hls_streamofblocks.h>
#include <hls_vector.h>

constexpr int W = 16;                     // floats per 512-bit beat = k-lanes
constexpr int NPE = 32;                   // processing elements in the chain
constexpr int CPE = 2;                    // output columns (lanes) per PE
constexpr int CL = NPE * CPE;             // column lanes (output columns per cycle)
constexpr int HPG = CL / W;               // 16-float pieces per column group
constexpr int RB = 16;                    // rows of A per block
constexpr int NT = 128;                   // columns of B per tile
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

// block floating point formats (signed mantissas; widths chosen for 2 DSPs per product and
// near-float32 accuracy: A keeps a float's full 24-bit significand, B 9 more bits of headroom)
#ifndef BFP_MA
#define BFP_MA 25
#endif
#ifndef BFP_MB
#define BFP_MB 34
#endif
constexpr int MA = BFP_MA;                // A mantissa bits (rounded to MA-1 magnitude bits)
constexpr int MB = BFP_MB;                // B mantissa bits (truncated, MB-1 magnitude bits)
constexpr int MA_MAG = MA - 1, MB_MAG = MB - 1;
static_assert(MA_MAG <= 24 && MB_MAG >= 24, "A is rounded from, B widened from, a 24-bit significand");
static_assert(MA + MB + 4 <= 64, "the exact 16-product sum must convert through int64");
// a = ma * 2^(eA - (126 + MA_MAG)), b = mb * 2^(eB - (126 + MB_MAG)), eA/eB = biased float
// exponent of the group's largest element
constexpr int SCALE_BIAS = (126 + MA_MAG) + (126 + MB_MAG);
typedef ap_int<MA> ma_t;
typedef ap_int<MB> mb_t;
typedef ap_uint<8> ex_t;
typedef ap_int<MA + MB> prod_t;           // exact 18x27 product
typedef ap_int<MA + MB + 4> sum_t;        // exact sum of 16 products

typedef hls::vector<float, W> vec16;
typedef hls::vector<float, CPE> vecp;     // one PE's outputs for one (row, group)
typedef hls::vector<float, CL> vecc;      // one column group of outputs
struct abeat_t {                          // one A beat, aligned
    ma_t m[W];
    ex_t e;
};
struct bpiece_t {                         // 16 aligned B values and their group exponents
    mb_t m[W];
    ex_t e[W];
};
typedef abeat_t ablk_t[RB * KBMAX];       // one block of RB rows of A, row-major beats

// ---- float bit helpers -------------------------------------------------------------------
static unsigned f2u(float f) {
#pragma HLS INLINE
    union { float f; unsigned u; } c;
    c.f = f;
    return c.u;
}

static float u2f(unsigned u) {
#pragma HLS INLINE
    union { float f; unsigned u; } c;
    c.u = u;
    return c.f;
}

static ex_t exp_of(float f) {
#pragma HLS INLINE
    return (f2u(f) >> 23) & 0xFF;
}

// 24-bit significand with the hidden bit; zero and denormals become 0
static ap_uint<24> sig_of(float f) {
#pragma HLS INLINE
    const unsigned b = f2u(f);
    return ((b >> 23) & 0xFF) ? (ap_uint<24>)((1u << 23) | (b & 0x7FFFFF)) : (ap_uint<24>)0;
}

static ex_t max16(const ex_t e[W]) {
#pragma HLS INLINE
    ex_t m8[8], m4[4], m2[2];
    for (int i = 0; i < 8; i++) m8[i] = e[2 * i] > e[2 * i + 1] ? e[2 * i] : e[2 * i + 1];
    for (int i = 0; i < 4; i++) m4[i] = m8[2 * i] > m8[2 * i + 1] ? m8[2 * i] : m8[2 * i + 1];
    for (int i = 0; i < 2; i++) m2[i] = m4[2 * i] > m4[2 * i + 1] ? m4[2 * i] : m4[2 * i + 1];
    return m2[0] > m2[1] ? m2[0] : m2[1];
}

// A mantissa for value f in a group whose largest exponent is emax:
// round(f * 2^((126 + MA_MAG) - emax)), saturated to MA_MAG bits
static ma_t align_a(float f, ex_t emax) {
#pragma HLS INLINE
    const int rs = (int)(ap_uint<8>)(emax - exp_of(f)) + (24 - MA_MAG);
    const ap_uint<26> t = (ap_uint<26>)sig_of(f) + ((rs > 0 && rs < 26) ? (ap_uint<26>)1 << (rs - 1) : (ap_uint<26>)0);
    ap_uint<25> mag = (rs >= 26) ? (ap_uint<25>)0 : (ap_uint<25>)(t >> rs);
    const ap_uint<25> mmax = ((ap_uint<25>)1 << MA_MAG) - 1;
    if (mag > mmax) mag = mmax;
    return (f2u(f) >> 31) ? (ma_t)(-(ap_int<MA + 1>)mag) : (ma_t)mag;
}

// B mantissa for value f in a group whose largest exponent is emax:
// f * 2^((126 + MB_MAG) - emax), truncated
static mb_t align_b(float f, ex_t emax) {
#pragma HLS INLINE
    const ap_uint<8> sh = emax - exp_of(f);
    const ap_uint<MB_MAG> sigw = (ap_uint<MB_MAG>)sig_of(f) << (MB_MAG - 24);
    const ap_uint<MB_MAG> mag = (sh >= MB_MAG) ? (ap_uint<MB_MAG>)0 : (ap_uint<MB_MAG>)(sigw >> sh);
    return (f2u(f) >> 31) ? (mb_t)(-(ap_int<MB + 1>)mag) : (mb_t)mag;
}

// f * 2^d by exponent arithmetic (f is an exactly converted integer, so it is 0 or normal)
static float ldexp2(float f, int d) {
#pragma HLS INLINE
    const unsigned b = f2u(f);
    const int ex = (b >> 23) & 0xFF;
    const int ne = ex + d;
    if (ex == 0 || ne <= 0) return 0.0f;                       // zero, or below float range
    if (ne >= 255) return u2f((b & 0x80000000u) | 0x7F800000u);  // above float range
    return u2f((b & 0x807FFFFFu) | ((unsigned)ne << 23));
}

static abeat_t align_A(const vec16 &v) {
#pragma HLS INLINE
    ex_t e[W];
    for (int u = 0; u < W; u++) e[u] = exp_of(v[u]);
    abeat_t r;
    r.e = max16(e);
    for (int u = 0; u < W; u++) r.m[u] = align_a(v[u], r.e);
    return r;
}

// ---- B pieces ----------------------------------------------------------------------------
// N == 1: piece kb = B[kb*16 .. kb*16+15] (16 rows of the single column); otherwise piece
// (kb, q, u) = B[kb*16 + u][j0 + q*16 .. +15] for q < ceil(nt/16), so that the 16 rows of
// every (kb, q) group arrive together for align_B.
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
        int u = 0, q = 0, k0 = 0;
    load_b_read_aligned:
        for (int t = 0; t < K * Q; t++) {
#pragma HLS PIPELINE II=1
            vec16 v;
            for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                v[c] = B[((long)(k0 + u) * NB + jb0 + q) * W + c];
            }
            ps.write(v);
            if (++u == W) {
                u = 0;
                if (++q == Q) { q = 0; k0 += W; }
            }
        }
    } else {
        // general N (not graded): assemble each piece from single reads
        int u = 0, q = 0, k0 = 0;
    load_b_read_general:
        for (int t = 0; t < K * Q; t++) {
#pragma HLS PIPELINE
            vec16 v;
            for (int c = 0; c < W; c++) {
#pragma HLS UNROLL
                const int j = q * W + c;
                v[c] = (j < nt) ? B[(long)(k0 + u) * N + j0 + j] : 0.0f;
            }
            ps.write(v);
            if (++u == W) {
                u = 0;
                if (++q == Q) { q = 0; k0 += W; }
            }
        }
    }
}

// Convert B pieces to block floating point. N == 1: each piece is one group (16 rows of the
// column). Otherwise each run of 16 pieces (rows) is a group per column: buffer one group
// while emitting the previous one, so the stream keeps one piece per cycle.
static void align_B(hls::stream<vec16> &rin, hls::stream<bpiece_t> &pout, int N, int ngroups) {
    if (N == 1) {
    align_b_n1:
        for (int g = 0; g < ngroups; g++) {
#pragma HLS PIPELINE II=1
            const vec16 v = rin.read();
            ex_t e[W];
            for (int u = 0; u < W; u++) e[u] = exp_of(v[u]);
            const ex_t emax = max16(e);
            bpiece_t p;
            for (int u = 0; u < W; u++) {
                p.m[u] = align_b(v[u], emax);
                p.e[u] = emax;
            }
            pout.write(p);
        }
        return;
    }
    vec16 buf0[W], buf1[W];
    ex_t efill[W], eout[W];
#pragma HLS ARRAY_PARTITION variable=efill complete
#pragma HLS ARRAY_PARTITION variable=eout complete
    int u = 0, g = 0;
align_b_rows:
    for (int t = 0; t < (ngroups + 1) * W; t++) {
#pragma HLS PIPELINE II=1
        // emit row u of group g-1 (held in the other buffer) with that group's exponents
        if (g > 0) {
            const vec16 row = (g & 1) ? buf0[u] : buf1[u];
            bpiece_t p;
            for (int c = 0; c < W; c++) {
                p.m[c] = align_b(row[c], eout[c]);
                p.e[c] = eout[c];
            }
            pout.write(p);
        }
        // take row u of group g, tracking each column's largest exponent
        if (g < ngroups) {
            const vec16 v = rin.read();
            if (g & 1) buf1[u] = v; else buf0[u] = v;
            for (int c = 0; c < W; c++) {
                const ex_t e = exp_of(v[c]);
                efill[c] = (u == 0 || e > efill[c]) ? e : efill[c];
            }
        }
        if (++u == W) {
            u = 0;
            g++;
            for (int c = 0; c < W; c++) eout[c] = efill[c];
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

// Align each beat and group the beats into double-buffered blocks of RB rows (last block may
// be partial; its unused rows hold stale data whose outputs write_C discards).
static void pack_A(hls::stream<vec16> &as, hls::stream_of_blocks<ablk_t> &ab, int M, int KB, int nblk) {
pack_blocks:
    for (int blk = 0; blk < nblk; blk++) {
        hls::write_lock<ablk_t> buf(ab);
        const int rows = (M - blk * RB < RB) ? M - blk * RB : RB;
    pack_beats:
        for (int b = 0; b < rows * KB; b++) {
#pragma HLS PIPELINE II=1
            buf[b] = align_A(as.read());
        }
    }
}

// Replay each block in the (kb, row, group) order the PEs consume: one beat per PE iteration.
static void feed_A(hls::stream_of_blocks<ablk_t> &ab, hls::stream<abeat_t> &aout, int KB, int S, int nblk) {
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
static sum_t tree_sum16(const prod_t p[W]) {
#pragma HLS INLINE
    ap_int<MA + MB + 1> s8[8];
    ap_int<MA + MB + 2> s4[4];
    ap_int<MA + MB + 3> s2[2];
    for (int i = 0; i < 8; i++) s8[i] = (ap_int<MA + MB + 1>)p[2 * i] + p[2 * i + 1];
    for (int i = 0; i < 4; i++) s4[i] = (ap_int<MA + MB + 2>)s8[2 * i] + s8[2 * i + 1];
    for (int i = 0; i < 2; i++) s2[i] = (ap_int<MA + MB + 3>)s4[2 * i] + s4[2 * i + 1];
    return (sum_t)s2[0] + s2[1];
}

// PE p: Bm[u][c][kb*S + s] / Be[c][kb*S + s] = mantissa / group exponent of
// B[kb*16 + u][j0 + s*CL + p*CPE + c]. Forwards every B piece and every A beat to the next
// PE, and emits one vecp per (row, group) during the last kb step.
static void pe(int p, hls::stream<bpiece_t> &bin, hls::stream<bpiece_t> &bout,
               hls::stream<abeat_t> &ain, hls::stream<abeat_t> &aout, hls::stream<vecp> &cout,
               int K, int N, int nt, int S, int KB, int nblk) {
    // B mantissas in block RAM (one BRAM18 per bank): as LUT RAM they cost ~4K LUTs per PE,
    // which pushed the 32-PE design over the LUT budget
    mb_t Bm[W][CPE][BT_DEPTH];
#pragma HLS ARRAY_PARTITION variable=Bm dim=1 complete
#pragma HLS ARRAY_PARTITION variable=Bm dim=2 complete
#pragma HLS BIND_STORAGE variable=Bm type=ram_s2p impl=bram
    ex_t Be[CPE][BT_DEPTH];
#pragma HLS ARRAY_PARTITION variable=Be dim=1 complete
#pragma HLS BIND_STORAGE variable=Be type=ram_s2p impl=lutram

    // phase 1: keep this PE's columns of the B tile (columns past nt hold garbage whose
    // outputs write_C discards). Pieces arrive as (kb, q, u) with u fastest.
    const bool colmode = (N == 1);
    const int Q = (nt + W - 1) / W;
    const int nb = colmode ? K / W : K * Q;
    int u0 = 0, q = 0, kbS = 0;
pe_load_b:
    for (int t = 0; t < nb; t++) {
#pragma HLS PIPELINE II=1
        const bpiece_t v = bin.read();
        bout.write(v);
        const int h = q % HPG;
        const int addr = colmode ? t : kbS + q / HPG;
        for (int c = 0; c < CPE; c++) {
#pragma HLS UNROLL
            const int lane = p * CPE + c;
            const bool mine = colmode ? (lane == 0) : (lane / W == h);
            for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
                const bool we = mine && (colmode || u == u0);
                const mb_t d = colmode ? v.m[u] : v.m[lane % W];
                if (we) Bm[u][c][addr] = d;
            }
            if (mine) Be[c][addr] = colmode ? v.e[0] : v.e[lane % W];
        }
        if (++u0 == W) {
            u0 = 0;
            if (++q == Q) { q = 0; kbS += S; }
        }
    }

    // phase 2: exact integer dot products per 16-value group, float accumulation
    float acc[RB * SMAX][CPE];
#pragma HLS ARRAY_PARTITION variable=acc dim=2 complete
    // bidx = kb*S + s (Bm/Be address), ridx = r*S + s (accumulator)
    int kb = 0, r = 0, s = 0, bidx = 0, ridx = 0;
pe_compute:
    for (int t = 0; t < nblk * KB * RB * S; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter dependent=true distance=16
        const abeat_t av = ain.read();
        aout.write(av);
        vecp o;
        for (int c = 0; c < CPE; c++) {
#pragma HLS UNROLL
            prod_t pr[W];
            for (int u = 0; u < W; u++) {
#pragma HLS UNROLL
                pr[u] = av.m[u] * Bm[u][c][bidx];    // MA x MB bits, exact
            }
            const sum_t sum = tree_sum16(pr);
            const float part = ldexp2((float)sum.to_int64(), (int)av.e + (int)Be[c][bidx] - SCALE_BIAS);
            const float v = (kb == 0 ? 0.0f : acc[ridx][c]) + part;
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
static void sink(hls::stream<abeat_t> &a, hls::stream<bpiece_t> &b, int na, int nb) {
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
                     int nt, int S, int KB, int nblk, int nbeats, int na, int nb, int ngroups,
                     int nout) {
#pragma HLS DATAFLOW
    hls::stream<vec16> braw("braw");
#pragma HLS STREAM variable=braw depth=4
    hls::stream<bpiece_t> bchain[NPE + 1];
#pragma HLS STREAM variable=bchain depth=4
    hls::stream<abeat_t> achain[NPE + 1];
#pragma HLS STREAM variable=achain depth=2
    hls::stream<vecp> outs[NPE];
#pragma HLS STREAM variable=outs depth=OUT_DEPTH
    hls::stream<vec16> as("as");
#pragma HLS STREAM variable=as depth=64
    hls::stream_of_blocks<ablk_t> ab;
    hls::stream<vecc> cs("cs");
#pragma HLS STREAM variable=cs depth=64

    load_B_read(B, braw, K, N, j0, nt);
    align_B(braw, bchain[0], N, ngroups);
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
    // B is read as one 512-bit beat per row piece (rows of a tile are N floats apart), so its
    // load speed is set by how many single-beat reads can be in flight against HBM latency:
    // 16 outstanding capped it near 0.13 beats/cycle (~1 ms per square call); 128 hides it.
    // The read buffer is outstanding x burst length, so bursts are capped at 16 beats.
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 depth=6144 max_widen_bitwidth=512 max_read_burst_length=64 num_read_outstanding=32
#pragma HLS INTERFACE m_axi port=B offset=slave bundle=gmem1 depth=11520 max_widen_bitwidth=512 max_read_burst_length=16 num_read_outstanding=128
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2 depth=8192 max_widen_bitwidth=512 max_write_burst_length=64 num_write_outstanding=16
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
        const int Q = (nt + W - 1) / W;
        const int na = nblk * KB * RB * S;                 // A beats through the chain
        const int nb = (N == 1) ? KB : K * Q;              // B pieces through the chain
        const int ngroups = (N == 1) ? KB : KB * Q;        // B alignment groups
        const int nout = nblk * RB * S;                    // output groups
        run_tile(A, B, C, M, K, N, j0, nt, S, KB, nblk, nbeats, na, nb, ngroups, nout);
    }
}
