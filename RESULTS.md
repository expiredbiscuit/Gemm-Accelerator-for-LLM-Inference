# U50 GEMM kernel: versions, builds and grader results

Each version lives in `versions/<version>/`: `src/` (kernel and testbench), `Makefile` (link
options differ between versions), `test/` (native C++ tests), and `reports/`: the HLS synthesis
estimate (`csynth.rpt`), the routed Vivado utilization (`*_util_routed.rpt`), and
`xclbin_info.txt`, which lists the achieved clocks. Bitstreams and build logs are not in the repo.

## Grader results (lower ms is better; higher tok/s is better)

| Run | Version | Square 768³ (ms) | N=1 (ms) | N=32 (ms) | tok/s | Kernel / HBM clock |
|---|---|---|---|---|---|---|
| #33 | v1 | 8.034 | 10.480 | 5.267 | 47.95 | 249.6 / 396.9 MHz |
| #42 | v1 (resubmitted by mistake) | 8.008 | 10.483 | 5.256 | 47.74 | same bitstream |
| #43 | v1.1 | 8.183 | 3.294 | 5.379 | 111.26 | 240.0 / 399.5 MHz |
| #48 | v1.2 | 5.052 | 3.645 | 3.625 | 104.12 | 213.8 / 364.4 MHz |
| #73 | v2.0 | 3.980 | 3.155 | 3.539 | 115.49 | 286 / 429 MHz |
| #72 | v2.1 | 4.002 | 3.208 | 3.581 | **117.57** | 294 / 450 MHz |
| #77 | v2.3 | 2.714 | 3.228 | 3.617 | 113.59 | 248 / 425 MHz |
| #115 | v2.3.1 | 2.726 | 3.554 | 3.574 | 104.81 | 211 / 378 MHz |
| — | v1.3 (built, not submitted) | | | | | 196 / 418 MHz |
| #131 | v2.3.2 | 2.087 | 3.295 | 3.599 | 103.03 | 266 / 405 MHz |
| #130 | v2.3.3 (v2.3.2 + separate HBM banks) | 2.146 | 3.200 | 3.217 | 114.66 | 254 / 443 MHz |
| latest (2026-10-09) | v3.4 | **1.317** | 3.456 | 3.461 | 106.47 | 240 / 385 MHz |

Square GFLOPS (0.906 GFLOP per call): v1 113, v1.2 179, v2.1 226, v2.3 334, v2.3.2 434, v3.4 688.

## Versions

| Version | Design | csynth estimate (DSP / LUT / BRAM18) | Status |
|---|---|---|---|
| v1 | 16 k-lanes x 16 column lanes broadcast array, float32, B in 256 on-chip banks, A in 16-row double-buffered blocks | 1309 / 128K / 324 | run #33 |
| v1.1 | v1 + N=1 C writes packed 16 rows per 512-bit beat (was one float per row, ~75 cycles each) | 1309 / 132K / 324 | run #43 |
| v1.2 | 32 column lanes; load_B reader/writer; B banks simple dual-port (removed a ~10K-fanout port mux) | 2592 / 303K / 68 | run #48 |
| v1.3 | v1.2 + B bank latency=3, small load_B FIFO, 2 Vivado strategies | 2592 / 303K / — | built, worse clock (stall-enable fanout grew) |
| v2-frp | free-running pipeline (`style=frp`) compute + reorder_A experiment | — | abandoned: N=32 hung in cosim |
| v2.0 | 1-D systolic chain: 16 PEs x 2 columns, A/B forwarded PE to PE, float32 | 2713 / 370K / 68 | run #73 |
| v2.0-mbtest | v2.0 with a multi-block cosim testbench | — | cosim only |
| v2.0.1 | v2.0 + deeper B FIFOs | — | cosim only; no speedup |
| v2.1 | v2.0 + block floating point (16-value groups share an exponent; 25-bit A x 34-bit B exact integer products, float32 accumulate) | 1244 / 386K / 68 | run #72 |
| v2.2 | v2.1 with 32 PEs (64 columns), 128-column tiles | 2409 / 636K (72%) / 68 | not built (LUT > 70%) |
| v2.3 | v2.2 with PE B mantissas in BRAM | 2409 / 504K / 2116 | run #77 |
| v2.3.1 | v2.3 + B port 128 reads in flight, bursts capped at 16 | 2409 / 504K / 2130 | run #115 |
| v2.3.2 | v2.3.1 + one dataflow region per call (tile loops inside processes, PE config passed down the chain), B read as one burst per tile row and regrouped on chip, single Performance_Explore implementation run | 2214 / 505K / 2130 | run #131 (266 / 405 MHz) |
| v2.3.3 | v2.3.2 kernel linked with A/B/C on HBM[0]/[1]/[2] | same | run #130 (254 / 443 MHz) |
| v3.0 | v2.3.2 + 18x27 BFP (1 DSP per MAC), 128 columns (32 PEs x 4), 256-column tiles, B in LUT RAM | 2342 / 659K / 114 | verified only |
| v3.1/v3.2 | v3.0 with B in BRAM (hls::vector word; HLS split it into 27-bit memories) / + separate HBM | 2342 / 525K / 2162 | v3.2 build FAILED: BRAM over-utilized (2704 > 2688) |
| v3.3 | v3.0 kernel + separate HBM | Vivado synth: LUT 369K (42%), LUT-as-memory 154K, BRAM 11% | build FAILED after 9 h: not routable (58 node overlaps; congestion from LUT-RAM B storage) |
| v3.4 | v3.0 + B as packed ap_uint<108> words, half in BRAM, half in LUT RAM + separate HBM | 2342 / 550K / 1138 (HLS est.); Vivado synth LUT 285K (33%), LUT-mem 86K, BRAM tiles 531 (39%) | submitted 2026-10-09: 1.317 / 3.456 / 3.461 / 106.47 (240 / 385 MHz) |

## Key findings
- N=1 / tok/s are HBM-bandwidth bound: ~12.1-12.6 GB/s from one HBM pseudo-channel (~85% of
  14.4 GB/s at 450 MHz). tok/s tracks the HBM clock; ~40% of each token is host-side overhead.
- N=32 also writes ~5.8 MB of C over the same channel (A + C ~ 12.5 GB/s).
- Broadcast designs (v1.x) were limited by wire delay and a chip-wide pipeline stall signal
  (kernel 196-250 MHz); the systolic chain (v2.x) reached 286-294 MHz with 16 PEs.
- Square overhead beyond compute was B loading: single 64-byte reads 3 KB apart (latency- and
  HBM-access-bound, ~0.9 ms per call in v2.1/v2.3, ~0.6 ms in v2.3.1).
- Block floating point (25x34) matched float32 accuracy (square max error 1.23e-5) with 2.2x
  fewer DSPs; 18x27 would be 1 DSP/MAC but error ~1e-6 x sum|ab|.
- v++ multi-strategy mode keeps the first qualifying run in list order (impl_1), not the best.
- Infrastructure: node05 cannot run Vitis tools (missing libtinfo.so.5) yet tools exit 0; home
  quota ~100 GB caused two build failures.
- v3.4 (2,048 MACs/cycle at 240 MHz): compute 0.92 ms, measured 1.317 ms -> 0.40 ms overhead per
  call (v2.3.2: 0.42 ms). B loading is not overlapped with compute: ~0.15-0.2 ms of it (12,288 B
  pieces per 256-column tile at 1/cycle, or 786 KB per tile at ~12 GB/s, x 3 tiles).
- v3.4 timing: the 10 worst kernel-clock paths (WNS -0.825 ns, 30,340 failing endpoints) are all in
  B loading (align_B regrouping registers eout_*, read_rows_any request path to gmem1, braw FIFO ->
  gmem1 read buffer). Worst HBM-clock paths (WNS -0.369 ns) are in the platform HBM switch
  (hmss_0/path_3/slice0_3 register slice): 1 LUT, 95% route -> placement distance.
