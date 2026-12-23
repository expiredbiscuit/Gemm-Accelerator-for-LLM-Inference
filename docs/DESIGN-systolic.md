# v2.0 — systolic compute core (design plan)

Starting point: `src/kernel.cpp` is a copy of v1.2 (run #48: square 5.052 ms, N=1 3.645 ms,
N=32 3.625 ms, 104.12 tok/s; kernel clock 213.8 MHz, HBM clock 364.4 MHz).

## Why

v1.2's clock is limited by long wires, not logic:
- one A beat (16 floats) is broadcast to all 512 multipliers;
- one read address (`bidx`) and one write source fan out to 512 LUTRAM B banks;
- a pipeline stall signal reaches ~60k registers;
- the kernel spans SLR0 (1651 DSP) and SLR1 (948 DSP): ~12.1k SLR crossings (52.6% of capacity).

A 1-D systolic chain replaces every broadcast with neighbour-to-neighbour links.

## Structure (float32, same math as v1.2)

```
read_A -> pack_A -> head -> PE[0] -> PE[1] -> ... -> PE[NPE-1]
                              |        |                 |
                              v        v                 v
                           out[0]   out[1]   ...    out[NPE-1]  -> collect -> write_C
```

- NPE processing elements, each owning CPE output columns (e.g. NPE=16, CPE=2 -> 32 columns,
  or NPE=32, CPE=1). Each PE is its own dataflow process with its own small FSM/pipeline.
- **A path:** each PE reads an A beat (+ small control: kb, last flag) from its input stream,
  forwards it unchanged to the next PE (stream depth 2), then multiplies it against its own
  B columns. No broadcast; each hop is one register stage.
- **B storage:** each PE holds only its columns: `float Bp[16][CPE][BT_DEPTH]` (local LUTRAM),
  so read addresses stay inside the PE.
- **B loading:** load_B pieces flow down the same chain; each PE keeps the columns it owns
  and forwards the rest.
- **Accumulators:** per PE, `acc[RB*SMAX][CPE]`, same (kb, r, s) order as v1.2, so the
  float-add latency is still hidden (reuse distance RB*S >= 16).
- **Outputs:** each PE writes finished values to its own output stream; `collect` reads the
  NPE streams in order and feeds the existing write_C (N=1 packing / aligned / general paths
  unchanged).
- No global stall: PEs are decoupled by FIFOs, so back-pressure stays local.

Expected effect: same multiply-adds per cycle as v1.2 (512) but no chip-wide nets, so the
kernel clock should approach 250-300 MHz and the HBM clock should recover (less SLR0
congestion). Square ~3.7-4.3 ms if the clock recovers; N=1/tok/s back to v1.1 level or better.

## Verification plan (same as v1.x)

native tests (graded + cosim + edge shapes) -> csim -> csynth (II=1 per PE, fanout messages,
resources) -> cosim (5 cases incl. N=80 multi-tile) -> hw build (64-128 GB, 5-6 h limit).

## v2.1 — block floating point (after v2.0 works)

- Each 16-value group (one A beat; the matching 16 B values per column) shares its max
  exponent; mantissas aligned to it as integers. A is aligned once per beat at the chain
  head (16 shifters total); B is aligned once at load time.
- Inside a PE: 16 integer products (DSP48E2 27x18, ~1 DSP per MAC) summed exactly (integer
  adds are 1 cycle), then one int->float conversion + one float add per column per beat.
- ~5x fewer DSPs per MAC than float -> room for 64+ columns, and short integer pipelines.
- Accuracy: error ~2^-17..2^-23 of each group's max -> far inside the 1e-2 check; exponent
  per group keeps any input range safe (plain fixed point is NOT safe: range unknown).
- Does not help N=1 / tok/s: A is float32 in HBM by contract, so the bytes read are the same.
