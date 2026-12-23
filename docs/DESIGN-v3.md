# v3 — dense fixed-point systolic array (design notes)

Starting point: v2.3.2 (64 columns, block floating point 25x34, systolic PE chain, config chain,
burst B reads). Target: square ~1 ms (~900 GFLOPS) without losing N=1,
N=32 or tok/s.

## Why v2.x cannot get there by tuning
- Square needs ~1500+ multiply-adds per cycle at ~300 MHz (v2.3: 1024 per cycle, 334 GFLOPS
  measured at 248 MHz).
- Doubling v2.3 to 128 columns would need ~4100 DSPs (25x34 products are 2 DSPs) and ~2x the PE
  LUTs (the 60-bit integer adder trees and int->float conversion dominate PE LUTs). LUT would
  be ~90%+ — not buildable.

## Core idea: one DSP per multiply-add, sums inside the DSPs
- Block floating point with 18-bit A and 27-bit B mantissas: one DSP48E2 (27x18) per product.
  |product| < 2^43, sum of 16 < 2^47: fits the DSP's 48-bit accumulator exactly.
- Sum the 16 products of a column through the DSP post-adders and the dedicated PCOUT->PCIN
  cascade (a 16-DSP chain per column), not LUT adder trees. Only the final 48-bit sum leaves
  the chain: one int->float conversion + one float add per column per beat, as in v2.x.
- Accuracy: error ~1e-6 x sum|a*b| (measured in v2.1 with 18x27): ~2e-4 for the graded [-1,1]
  data (limit 1e-2). Larger-magnitude inputs reduce the margin; keep 25x34 as a fallback.

## Geometry (to be sized after the DSP-cascade probe)
- 128 columns (2048 MACs/cycle): ~16 DSP (chain) + ~2 DSP (float add) per column -> ~2300 DSPs.
- Tile width NT = 256, S = 2: square = 3 tiles; A re-read 3x (7 MB, ~0.6 ms) under ~0.9 ms of
  compute at 250 MHz -> square ~1.0-1.1 ms (+ B loading ~0.1 ms); ~0.9 ms at 300 MHz.
- B storage per column: 16 banks x (KBMAX * SMAX = 96) x 27 bits -> LUTRAM (~64 LUTs/bank,
  ~130K LUTs) or BRAM; BRAM is already 79% in v2.3.2, so LUTRAM or URAM packing is needed.
- N=1 / N=32 / tok/s unchanged (bandwidth-bound); v2.3.3's separate HBM banks carry over.

## Risks / open questions
1. Will HLS infer the DSP cascade (mul-add chain) from C++? -> build/dsp_probe/ compares tree
   vs chain coding styles (DSP / LUT per 16 MACs).
2. Timing of a 16-deep cascade with input skew (A must be delayed one stage per DSP).
3. BRAM/LUTRAM budget for B at 128 columns.
4. Chain length (64 PEs x 2 columns, or 32 x 4) vs skew/latency.
