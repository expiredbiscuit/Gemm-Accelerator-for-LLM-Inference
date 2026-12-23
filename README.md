# A GEMM kernel for the Alveo U50, from 8 ms to 1.3 ms

This is a single-precision matrix-multiply kernel (`C = A · B`) for the AMD/Xilinx **Alveo U50**,
written in Vitis HLS C++. It was built for a course mini-project. The grader times the kernel
on a 768³ square GEMM and on the matrix shapes of a small language model. It then runs that
model (TinyStories, 15M parameters) with every matrix multiply on the kernel, and reports
tokens per second.

The design went through **19 versions in three families**: a broadcast array, a systolic chain,
and a dense block-floating-point array. This README goes through them in order. For each
version it says what limited the one before, what changed, and what the change did on the
hardware.

| | First build (v1) | Submitted (v2.1) | Fastest square (v3.4) |
|---|---|---|---|
| Square 768³ | 8.034 ms | 4.002 ms | **1.317 ms** (688 GFLOPS) |
| N=1 (4 shapes) | 10.480 ms | 3.208 ms | 3.456 ms |
| N=32 (4 shapes) | 5.267 ms | 3.581 ms | 3.461 ms |
| TinyStories | 47.95 tok/s | **117.57 tok/s** | 106.47 tok/s |
| Kernel / HBM clock | 250 / 397 MHz | 294 / 450 MHz | 240 / 385 MHz |

v2.1 had the best tokens/sec of all the builds. v3.4 cut the square time 6.1× from v1, but its size lowered the HBM clock and cost
9% of tokens/sec. That trade-off between kernel size and HBM clock runs through the whole
project.

---

## Contents

1. [The problem](#the-problem)
2. [What limits each score](#what-limits-each-score)
3. [Repository layout](#repository-layout)
4. [The design journey](#the-design-journey)
   - [Starting point: the placeholder](#starting-point-the-placeholder)
   - [Family 1: broadcast array (v1 – v1.3)](#family-1-broadcast-array-v1--v13)
   - [Family 2: systolic chain (v2.0 – v2.3.3)](#family-2-systolic-chain-v20--v233)
   - [Family 3: one DSP per multiply-add (v3.0 – v3.4)](#family-3-one-dsp-per-multiply-add-v30--v34)
5. [Results](#results)
6. [Lessons](#lessons)
7. [What's left](#whats-left)
8. [Building and testing](#building-and-testing)

---

## The problem

The grader calls exactly this function:

```c
extern "C" void gemm(const float *A, const float *B, float *C, int M, int K, int N);
// C[M×N] = A[M×K] · B[K×N]   row-major float32; M, K, N arrive at run time
```

One bitstream must handle every graded shape: K up to 768, M up to 32,000, and any N ≥ 1.

| Score | What runs |
|---|---|
| **Square** | 768 × 768 × 768 |
| **N=1** | four (M, K) shapes, (288, 288), (768, 288), (288, 768), (32000, 288), at N = 1 |
| **N=32** | the same four shapes at N = 32 |
| **tok/s** | TinyStories writes 256 tokens, making 43 N=1 calls per token |

Every output must be within 1e-2 of the exact result.

The U50 has 5,952 DSPs, 872K LUTs and two chip regions (SLRs). Its 8 GB of HBM2 is split into
32 pseudo-channels of 14.4 GB/s each.

## What limits each score

Each optimization below targets one of these three limits.

- **N=1 and tok/s are limited by memory bandwidth.** A matrix-vector product reads each weight
  once and uses it once. One token streams 60.75 MB of weights. At one HBM channel's 14.4 GB/s
  peak that takes at least 4.2 ms, whatever the compute. So tok/s depends on how fast A streams,
  which in turn depends on the **HBM clock** the build reaches (450 MHz at most).
- **Square is limited by compute.** 768³ is 453M multiply-adds. The time is about
  453M ÷ (multiply-adds per cycle × kernel clock). At 512 per cycle and 300 MHz that is 2.95 ms.
  Reaching about 1 ms needs roughly 1,500+ multiply-adds per cycle.
- **N=32 sits in between.** Each A element is reused 32 times, but A and C still share HBM
  bandwidth.

On top of all three is the clock. The kernel targets 300 MHz, and the tools lower the clock
when timing fails. A bigger or more congested design lowers both the kernel clock and the HBM
clock.

## Repository layout

```
README.md               this file
RESULTS.md              every graded run, every version, key measurements
docs/
  DESIGN-systolic.md       plan written before v2.0: why a systolic chain, why block floating point
  DESIGN-v3.md             plan written before v3.0: one DSP per multiply-add
common/                 build files shared by every version (symlinked into each version folder)
  env.sh  slurm.sh  hls_config.cfg  native.sh  scripts/
versions/<version>/     one folder per version, v1 … v3.4
  src/kernel.cpp           the kernel (its header comment describes that version's design)
  src/kernel_tb.cpp        csim / cosim testbench
  Makefile                 csim / csynth / cosim / hw targets (link options change between versions)
  test/                    native C++ tests: edge shapes, block-floating-point range check
  reports/                 csynth.rpt (HLS estimate), *_util_routed.rpt (Vivado), xclbin_info.txt (clocks)
```

The bitstreams (about 45 MB each) and build logs are not in the repo.

---

## The design journey

Each entry gives the **problem** it addresses, the **change**, and the **result** on the
grader. Run numbers (#NN) are grader submissions.

### Starting point: the placeholder

The course starter is a triple loop. Its inner loop runs at **II = 8**: each float add waits
for the previous one, because they all accumulate into one sum. It reaches about 2 tok/s.

---

### Family 1: broadcast array (v1 – v1.3)

#### v1: a tiled 16 × 16 broadcast array · [`versions/v1`](versions/v1)

**Problem:** the placeholder does one multiply-add every 8 cycles.

**Change:**
- **B is processed in tiles of 64 columns.** Each K × 64 tile is loaded on chip into
  16 k-banks × 16 column-banks (256 banks), so a 16 × 16 piece can be read every cycle.
- **A is streamed as 512-bit beats** (16 floats per beat), in double-buffered blocks of 16 rows.
- **Compute is 16 k-lanes × 16 column lanes, 256 multiply-adds per cycle.** Each A beat is
  broadcast to every column lane.
- **The loop order is (k-beat, row, column group).** An accumulator is reused only every
  16 cycles or more, which is longer than the float adder's latency, so the pipeline runs at
  **II = 1** without splitting the sum.
- **The number of column groups per tile (S) follows N:** 1 for N=1 (memory-bound), 2 for N=32,
  and 4 for N ≥ 64 (compute-bound).
- Shapes outside the fast path (K not a multiple of 16, or K > 768) use a simple loop. None of
  the graded shapes do.

**Result (#33):** square 8.034 ms, N=1 10.480 ms, N=32 5.267 ms, 47.95 tok/s, at 250 / 397 MHz.
- Square is close to its compute bound: 453M ÷ 256 ÷ 250 MHz = 7.1 ms.
- N=1 is far slower than its bandwidth bound, which v1.1 fixes.

#### v1.1: pack N=1 outputs into full-width writes · [`versions/v1.1`](versions/v1.1)

**Problem:** for N=1, v1 wrote C one float per row, and each single-float write took about
75 cycles. The four N=1 shapes have 33,344 output rows. 33,344 × 75 cycles at 250 MHz is
about 10 ms, nearly the whole N=1 time.

**Change:** `write_C` packs the 16 outputs of each 16-row block into one 512-bit write. Making
the row block exactly one beat wide (16 rows) makes this a single write. When N is a multiple of
16, it writes full 512-bit pieces.

**Result (#43):**
- N=1 went from 10.48 to **3.294 ms** (3.2×), and tok/s from 47.95 to **111.26** (2.3×).
- Square was unchanged (8.18 ms).

#### v1.2: double the column lanes · [`versions/v1.2`](versions/v1.2)

**Problem:** square was compute-bound at 256 multiply-adds per cycle.

**Change:**
- **32 column lanes, 512 multiply-adds per cycle.**
- **`load_B` is split into a reader feeding a single writer.** The reader chooses the access
  pattern, so the B bank write ports no longer need path-select multiplexers.
- **The B banks are bound as simple dual-port RAM.** This removed a port multiplexer with a
  fanout of about 10K.

**Result (#48):**
- Square went from 8.18 to **5.052 ms**.
- The kernel clock fell to 214 MHz and the HBM clock to 364 MHz. N=1 got slower (3.65 ms) and
  tok/s fell to 104.
- This was the first sign that a bigger kernel costs tok/s.

#### v1.3: pipeline the long wires · [`versions/v1.3`](versions/v1.3)

**Problem:** v1.2's clock.

**Change:**
- The B banks get `latency=3`, which registers their inputs and outputs so the long nets to 512
  banks (some across the SLR boundary) get extra pipeline stages.
- The `load_B` FIFO goes from depth 32 to 2.
- Vivado runs two implementation strategies in parallel.

**Result:** built but not submitted. The kernel clock got *worse*, at **196 MHz**. The extra
stages made the pipeline's stall-enable net larger.

#### Diagnosis: wires, not logic

The v1.2 timing reports ([`docs/DESIGN-systolic.md`](docs/DESIGN-systolic.md)) showed that the
clock was limited by long nets, not by arithmetic:
- one A beat (16 floats) was broadcast to all **512 multipliers**;
- one B read address and one write source fanned out to **512 LUT-RAM banks**;
- a pipeline **stall signal reached about 60K registers**;
- the kernel spanned both SLRs (1,651 DSPs in SLR0 and 948 in SLR1), using about 12.1K SLR
  crossings (52.6% of capacity).

Registers can't fix a signal that must reach the whole chip in one cycle. The array itself had
to change.

#### v2-frp: a free-running pipeline (abandoned) · [`versions/v2-frp`](versions/v2-frp)

**Idea:** keep the broadcast array but remove the global stall. The compute loop uses
`#pragma HLS PIPELINE style=frp` (a free-running pipeline: no chip-wide stall, with back-pressure
handled at the streams). A new `reorder_A` stage turns row-major A into the (k-beat, row) order
that compute consumes, and B banks hold 512-bit words.

**Result:** N=32 **hung in co-simulation.** Abandoned in favour of the systolic chain.

---

### Family 2: systolic chain (v2.0 – v2.3.3)

#### v2.0: a 1-D systolic chain · [`versions/v2.0`](versions/v2.0)

**Problem:** the broadcasts and the chip-wide stall described above.

**Change:** every broadcast is replaced by a neighbour-to-neighbour link.

```mermaid
flowchart LR
  subgraph in[input stages]
    RA[read_A] --> PA[pack_A] --> FA[feed_A]
    LB[load_B]
  end
  FA -- A beats --> P0
  LB -- B pieces --> P0
  P0[PE 0] --> P1[PE 1] --> PD[...] --> P15[PE 15]
  P0 --> CO[collect]
  P1 --> CO
  P15 --> CO
  CO --> WC[write_C]
```

- **16 PEs × 2 columns × 16 k-lanes**: still 512 multiply-adds per cycle, the same as v1.2.
- **A beats enter PE 0 and move from PE to PE through depth-2 FIFOs.** Each hop is one register
  stage, and nothing is broadcast.
- **B pieces flow down the same chain ahead of the A beats.** Each PE keeps only its own columns
  in local memory, so B addresses never leave the PE.
- **Each PE sends finished sums to its own output FIFO.** `collect` gathers them, and `write_C`
  keeps v1.1's packed N=1 writes.
- **Each PE is a separate dataflow process, decoupled from the others by FIFOs.** Back-pressure
  stays local, and there is no global stall.

**Result (#73):**
- The kernel clock rose from 214 to **286 MHz**, and the HBM clock from 364 to 429 MHz.
- Square **3.980 ms**, N=1 **3.155 ms** (the best N=1 of any version), 115.49 tok/s.
- The cost was area: float32 multiply-adds took about 5 DSPs each, for 2,684 DSPs and
  241K LUTs.

#### v2.0-mbtest and v2.0.1: stress-testing the chain · [`v2.0-mbtest`](versions/v2.0-mbtest), [`v2.0.1`](versions/v2.0.1)

- **v2.0-mbtest** is a co-simulation testbench with multi-block cases: 3 full blocks, partial
  blocks, and N=1 over 4 blocks. They test how blocks hand off from one to the next as they move
  through the chain.
- **v2.0.1** deepens the B chain FIFOs from 2 to 4 and works out the PE output FIFO depth again
  (any depth is deadlock-free; one block plus the chain skew avoids stalls). Co-simulation
  showed **no speedup**, so it wasn't built.

#### v2.1: block floating point · [`versions/v2.1`](versions/v2.1) (submitted)

**Problem:** a float32 multiply-add costs about 5 DSPs plus many LUTs. That area drives the
routing congestion that lowers both clocks, and it blocks a larger array.

**Change:** block floating point (BFP).
- **Each group of 16 values along K shares one exponent**, that of its largest element. A group
  is one A beat, or 16 rows of one B column. The values become signed integer mantissas aligned
  to that exponent: **25 bits for A and 34 bits for B.**
- **A is aligned once per beat at the head of the chain (`pack_A`), and B once per tile
  (`align_B`).** The alignment shifters are not repeated in every PE.
- **Inside a PE:**
  - 16 exact integer products (2 DSPs per 25 × 34 product);
  - an exact integer sum;
  - one int-to-float conversion, scaled by 2^(eA + eB − bias);
  - one float32 accumulate.

  Only the conversion and the accumulate round.
- **Plain fixed point would not be safe**, because the input range is unknown. A per-group
  exponent handles any range.

**Result (#72):**
- For the same 512 multiply-adds per cycle, DSPs fell from 2,684 to **1,215** and LUTs from
  241K to **156K**.
- The kernel clock reached **294 MHz**, and the HBM clock **450 MHz**, its maximum. v2.1 is the
  only build that kept it.
- Square 4.002 ms, N=1 3.208 ms, N=32 3.581 ms, **117.57 tok/s**. That is the best tok/s of
  any build.
- Accuracy matched float32: the largest square-case error was 1.23e-5.

Square time breaks down into 3.01 ms of compute (512 per cycle at 294 MHz) and about 1 ms of
loading B for the 12 tiles.

#### v2.2: 32 PEs (not built) · [`versions/v2.2`](versions/v2.2)

**Problem:** square was compute-bound at 512 multiply-adds per cycle.

**Change:** 32 PEs (64 columns, **1,024 multiply-adds per cycle**) and 128-column tiles.

**Result:** HLS estimated 636K LUTs (72%). The B mantissas in LUT RAM cost about 4K LUTs per
PE. The design failed the 70%-LUT gate for starting a build, so it wasn't built.

#### v2.3: B mantissas in block RAM · [`versions/v2.3`](versions/v2.3)

**Problem:** v2.2 used too many LUTs because of B storage.

**Change:** each PE's B mantissa banks are bound to BRAM (one BRAM18 per bank) instead of
LUT RAM.

**Result (#77):**
- The LUT estimate fell to 504K, with 2,116 BRAM18 blocks.
- Square went from 4.00 to **2.714 ms** at 248 / 425 MHz, with 113.59 tok/s.
- Compute should take 1.78 ms, so about **0.9 ms was loading B**. The rows of a B tile are
  N floats apart, so B arrived as single 64-byte reads 3 KB apart, with only 16 reads in flight.
  That is about 0.13 beats per cycle, limited by HBM latency.

#### v2.3.1: more reads in flight · [`versions/v2.3.1`](versions/v2.3.1)

**Problem:** B loading was limited by latency.

**Change:** the B port's outstanding reads go from **16 to 128**. Bursts are capped at 16
beats, because the read buffer is outstanding reads × burst length.

**Result (#115):** B loading fell from about 0.9 to about 0.6 ms. The kernel clock dropped to
211 MHz and the HBM clock to 378 MHz, though, so square stayed flat at 2.726 ms and tok/s fell
to 104.81.

#### v2.3.2: one dataflow region per call, B read by tile row · [`versions/v2.3.2`](versions/v2.3.2)

**Problems:**
1. The top function started the dataflow region once per tile. The 32-PE chain filled and
   drained 6 times per square call, and each tile's scalar arguments were wired to all 32 PEs.
2. B was still read as single beats.
3. v++'s multi-strategy mode silently keeps the **first** implementation run that passes, not
   the best one.

**Change:**
- **One dataflow region per call.** Every process loops over the tiles itself, and each tile's
  settings travel down the chain as a **config word** passed from PE to PE. Nothing, not even a
  scalar, is broadcast to the 32 PEs.
- **B is read as one burst per tile row** (8 beats for a full 128-column tile). `align_B`
  regroups the rows on chip into the 16-row groups that BFP needs.
- **A single implementation run** with the `Performance_Explore` strategy.

**Result (#131):** at 266 / 405 MHz, square **2.087 ms** (434 GFLOPS). Overhead beyond
compute fell to about 0.42 ms. The low HBM clock held tok/s at 103.03.

#### v2.3.3: separate HBM channels · [`versions/v2.3.3`](versions/v2.3.3)

**Problem:** by default, A, B and C all sit on HBM channel 0. N=32's C writes and every B load
compete with the A stream.

**Change:** a link option only; the kernel is unchanged.
`--connectivity.sp gemm_1.A:HBM[0] --connectivity.sp gemm_1.B:HBM[1] --connectivity.sp gemm_1.C:HBM[2]`

**Result (#130):**
- N=32 went from 3.599 to **3.217 ms** (−11%, the best N=32 of any version).
- The HBM clock recovered to 443 MHz and tok/s to 114.66. Square was 2.146 ms.

---

### Family 3: one DSP per multiply-add (v3.0 – v3.4)

**Why a new family** ([`docs/DESIGN-v3.md`](docs/DESIGN-v3.md)): a square time of about 1 ms
(about 900 GFLOPS) needs roughly 1,500+ multiply-adds per cycle at about 300 MHz. Doubling
v2.3 to 128 columns at 25 × 34 bits would need about 4,100 DSPs and 90%+ of the LUTs. A
cheaper multiply-add was needed.

#### v3.0: 18 × 27 BFP, 128 columns · [`versions/v3.0`](versions/v3.0)

**Change:**
- **18-bit A × 27-bit B mantissas**, so each product fits exactly one DSP48E2 (27 × 18)
  multiplier. |product| < 2^43, and the sum of 16 products < 2^47, so the sums stay exact.
- **32 PEs × 4 columns = 128 columns, or 2,048 multiply-adds per cycle.** Tiles are 256 columns,
  so the square case is 3 tiles.
- B mantissas are stored in LUT RAM.
- **Accuracy is about 1e-6 × Σ|a·b|.** On the graded [−1, 1] data the largest error is 1.9e-4
  (square case), against a 1e-2 limit.
- **There is one known weak spot.** `test/range_tb.cpp` checks large, small, mixed-magnitude and
  half-zero inputs, and with 18 × 27 bits it flags the case where values *inside one 16-element
  group* span 1e-4 to 1e4. The small elements lose most of their 18-bit mantissa, and the error
  reaches 1.4e-4 × Σ|a·b|, against 1.8e-6 for v2.1's 25 × 34 format. The graded data never does
  this. Building with `-DBFP_MA=25 -DBFP_MB=34` restores float32-level accuracy at 2 DSPs per
  product.

**Result:** HLS estimated 2,342 DSPs, **659K LUTs (75%)** and 114 BRAM18 blocks. About 130K of
those LUTs were B storage (64 single-column LUT-RAM banks per PE). The design passed csim and
cosim but wasn't built.

#### v3.1 and v3.2: B in block RAM (failed on BRAM) · [`v3.1`](versions/v3.1), [`v3.2`](versions/v3.2)

**Change:** B is stored as one word per (row, address) that holds all 4 of a PE's columns
(4 × 27 = 108 bits), in BRAM. v3.2 is v3.1 plus separate HBM channels.

**Result:** HLS split the `hls::vector` word back into four 27-bit memories, one BRAM18 per
column. The v3.2 hardware build **failed: BRAM over-utilized (2,704 > 2,688).**

#### v3.3: B in LUT RAM with separate HBM (failed on routing) · [`versions/v3.3`](versions/v3.3)

**Change:** the v3.0 kernel, linked with separate HBM channels.

**Result:**
- Vivado synthesis fit easily, at 369K LUTs (42%). HLS had estimated 659K. But **154K LUTs
  were used as memory.**
- After 9 hours, implementation **failed: not routable** (58 node overlaps), from the
  congestion around the LUT-RAM B storage.

#### v3.4: split B between BRAM and LUT RAM · [`versions/v3.4`](versions/v3.4)

**Problem:** B storage. All of it in BRAM ran out of BRAM (v3.2); all of it in LUT RAM couldn't
be routed (v3.3).

**Change:**
- B is stored as **packed `ap_uint<108>` words**, which HLS cannot split.
- **Half of the 16 row banks are in BRAM** (3 BRAM18 each) **and half in LUT RAM.**
- A, B and C are on separate HBM channels.

**Result:**
- Vivado synthesis used 285K LUTs (33%), 86K LUTs as memory, and 531 BRAM tiles (39%).
- Built at 240 / 385 MHz: square **1.317 ms (688 GFLOPS, 6.1× v1)**, N=1 3.456 ms,
  N=32 3.461 ms, 106.47 tok/s.

Where v3.4's time goes:
- **Compute is 0.92 ms** (2,048 per cycle at 240 MHz). **The other 0.40 ms is overhead**, and
  B loading isn't overlapped with compute (about 0.15–0.2 ms of it).
- **The worst paths on the kernel clock are all in B loading**: the `align_B` regrouping
  registers, the read-request path, and the B FIFO to the read buffer. These held the clock at
  240 MHz instead of 300.
- **The worst paths on the HBM clock are in the platform's HBM switch** and come down to
  placement distance. The larger kernel pushed that logic apart, and the HBM clock fell to
  385 MHz, costing 9% of tok/s against v2.1.

---

## Results

Every graded run is listed in [`RESULTS.md`](RESULTS.md).

```mermaid
xychart-beta
  title "Square 768³ kernel time (ms) by version"
  x-axis ["v1", "v1.1", "v1.2", "v2.0", "v2.1", "v2.3", "v2.3.1", "v2.3.2", "v2.3.3", "v3.4"]
  y-axis "ms" 0 --> 9
  bar [8.034, 8.183, 5.052, 3.980, 4.002, 2.714, 2.726, 2.087, 2.146, 1.317]
```

| Version | Multiply-adds / cycle | Square (ms) | N=1 (ms) | N=32 (ms) | tok/s | Kernel / HBM MHz |
|---|---|---|---|---|---|---|
| v1 | 256 | 8.034 | 10.480 | 5.267 | 47.95 | 250 / 397 |
| v1.1 | 256 | 8.183 | 3.294 | 5.379 | 111.26 | 240 / 400 |
| v1.2 | 512 | 5.052 | 3.645 | 3.625 | 104.12 | 214 / 364 |
| v2.0 | 512 | 3.980 | **3.155** | 3.539 | 115.49 | 286 / 429 |
| **v2.1** (submitted) | 512 | 4.002 | 3.208 | 3.581 | **117.57** | 294 / **450** |
| v2.3 | 1,024 | 2.714 | 3.228 | 3.617 | 113.59 | 248 / 425 |
| v2.3.1 | 1,024 | 2.726 | 3.554 | 3.574 | 104.81 | 211 / 378 |
| v2.3.2 | 1,024 | 2.087 | 3.295 | 3.599 | 103.03 | 266 / 405 |
| v2.3.3 | 1,024 | 2.146 | 3.200 | **3.217** | 114.66 | 254 / 443 |
| v3.4 | 2,048 | **1.317** | 3.456 | 3.461 | 106.47 | 240 / 385 |

Area of the built designs (routed):

| Design | LUTs | DSPs | BRAM tiles | Kernel / HBM MHz | tok/s |
|---|---|---|---|---|---|
| v1.1 | 115K | 1,313 | 66 | 240 / 400 | 111.26 |
| v2.0 | 241K | 2,684 | 73 | 286 / 429 | 115.49 |
| v2.1 | 156K | 1,215 | 73 | 294 / 450 | 117.57 |
| v2.3.3 | 184K | 2,216 | 614 | 254 / 443 | 114.66 |
| v3.4 | 275K | 2,855 | 530 | 240 / 385 | 106.47 |

**Why v2.1 was submitted.** It had the best TinyStories tok/s of all the builds. tok/s follows the
HBM clock, and v2.1 is the only build that kept it at 450 MHz. Its 512 multiply-adds per cycle
are already far more than N=1 needs. A token takes about 8.5 ms: about 5.0 ms streams 60.75 MB
of weights at 12.15 GB/s (84% of one channel's peak), and about 3.5 ms is host and per-call
overhead outside the kernel.

## Lessons

- **Wires and fanout set the clock, not the arithmetic.** Broadcasts and chip-wide stall
  signals cost more than the logic they drive. Adding pipeline registers (v1.3) made things
  worse, and the systolic chain fixed them.
- **tok/s follows the HBM clock, and a larger kernel lowers it.** Extra compute helped square
  but cost tok/s.
- **Block floating point halved DSP use at float32-level accuracy** (25 × 34 bits). At 18 × 27
  bits it reaches one DSP per multiply-add.
- **HLS estimates mislead.** LUT estimates ran 1.8–2.5× high, and memory mapping can surprise:
  HLS split a 108-bit vector into 27-bit BRAMs (v3.2). Judge fit from Vivado synthesis.
- **Storage placement matters as much as storage size.** All-BRAM ran out of BRAM, and
  all-LUT-RAM couldn't be routed. Splitting B half and half (v3.4) worked.
- **Check what the tools actually did.** v++'s multi-strategy mode keeps the first passing run,
  not the best. One cluster node lacked a library, yet the tools still returned success. A
  hidden ~100 GB home quota failed two builds.

## What's left

- **Overlap B loading with compute in v3.4** (about 0.15–0.2 ms per call), and fix the
  B-loading paths that hold the kernel clock at 240 MHz. At 300 MHz, compute alone would be
  0.74 ms.
- **Keep the HBM clock at 450 MHz with a large kernel.** Its failing paths are placement
  distance in the platform's HBM switch.
- **Stream A faster for N=1.** v2.1 reads at 12.15 GB/s, 84% of one HBM channel's 14.4 GB/s
  peak. Getting closer to that peak shortens the ~5.0 ms of each token spent streaming weights.
- **Trim per-call latency.** There are 43 calls per token, so each microsecond saved per call
  is worth about 0.5% of tok/s.

## Building and testing

You need Vitis HLS / v++ **2025.1**, XRT, and the `xilinx_u50_gen3x16_xdma_5_202210_1` platform.
`common/env.sh` sets the course cluster's install paths and license server; edit it for your
machine.

```bash
cd versions/v3.4          # or any version
./test/native.sh          # plain g++ against the HLS headers: graded, cosim, edge and BFP range tests
make csim                 # C simulation of all 9 graded cases
make cosim                # C/RTL co-simulation on small shapes (checks II and timing too)
make hw                   # bitstream, ~1 h (v3.3 ran 9 h); on Slurm: ./slurm.sh hw
```

`native.sh` reads the HLS headers from `/home/Xilinx/2025.1/Vitis/include`. Set `VITIS_INCLUDE`
to use another location. `make submit` and `scripts/` talk to the course grader, so they only
work inside the course.

Each version went through the same steps before its hardware build: native tests, then csim,
then csynth (check II = 1, fanout warnings and LUT ≤ 70%), then cosim (including multi-tile
cases). From v2.0 on, the hardware build was queued behind the verify jobs as a Slurm `afterok`
dependency. A script then checked the logs again before starting the build. It required a cosim
PASS with no memory-model warnings. From v2.3.1 it also required the `.xo` to be newer than the
source, LUT use of at most 70%, and home disk use under the quota.
