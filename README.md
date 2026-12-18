# CRC-Constrained Traceback With Homomorphic Quotient Trellises, Zero-Net-Memory Bounds, and a One-Kibibyte Postorder Index

**Current Submission Package: Manuscript Rev61 / Technical Supplement Rev49**

This repository contains the complete, self-contained C source, multi-process experimental scripts, raw measurement archives, and LaTeX manuscript files reproducing every table, figure, statistical test, and exactness audit in the paper.

> **Historical archives:** All earlier exploratory, fixed-depth RIS-link, and Rev25–Rev60 artifacts remain preserved in this repository's Git history, tags, and [GitHub Releases](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases). Obsolete working-tree copies are removed from `main` so the submission tree stays small and auditable.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `bench_v57.c` | Standalone C implementation of all 25 exact `binary64` decoders (Theorem 2 branchless AVX2 `Dual-QPT-16x2`; Corollary 2 exact 15-level `Nib17` packing and all-16-bit `Quad-QPT`), dyadic block-floating-point 7-bit-LLR `int16` decoders (`BFP-i16`: `FXP-SB-Post-QPT` / `FXP-SB-Post-Nib17`, including flagless `L=256`), exact scalar and Corollary 3 candidate-shifted `FE_UPWARD` Jensen-AVX2 Proposition 9 Log-MAP (`go59_forney`, `go61_forney_avx2`), exact `L_list`-SLVD (`go59_slvd_list`), and the end-to-end 2D-SIMD zero-tail TBCC list decoder (`go61_tbcc_e2e`). |
| `run_v57_experiments.py` | 3-OS-process randomized timing harness (`L ∈ {122,123,126}`, ranks 16/32, flagless `L=256`, `BFP-i16`), `2^±830 / 10^±250` homogeneity audit, `2^-10` rounding audit, 655,360-word SNR sweep with paired McNemar non-inferiority and Proposition 9 certificates (`snr`), TBCC (`tbcc`), mismatch + external SLVD (`ext`), and `FE_UPWARD` / Nib17 Pareto / wireless-channel suite (`v61`). Writes `.npz` files into `data/`. |
| `gen_tables_and_figs_v57.py` | Rebuilds main Tables II–V, Supplement Tables S2–S3, 4000-replicate Bonferroni CIs, and Figs. 3–4 from `data/*.npz` into `paper/`, and prints all summary numbers used in the text and Supplement Tables S5–S7. |
| `margin.ps1`, `forest.py` | Second-match margin audit (Table S4) and 10,000-forest flagless postorder structural verification (Supplement S.III). |
| `data/` | Raw `.npz` archives: `v57_m{2,3,6}_r{16,32}_rep{1..3}`, `v57_fxp_r{16,32}_rep{1..3}`, `v57_L256_rep{1..3}`, `v57_fxp256_rep{1..3}`, `v57_snr_sweep`, `v57_tbcc`, `v59_forney_ext`, `v61_innovations`. All were recorded in one clock/thermal session on a pinned core. |
| `paper/` | Compiled PDFs (`Paired_Deviations_Manuscript_61.pdf`, `Paired_Deviations_Technical_Supplement_49.pdf`) and LaTeX sources (`main.tex`, `methods.tex`, `supp.tex`, `refs.tex`, `font.tex` with Tectonic TeX Gyre Termes fallback, generated tables, figures). |
| `SHA256SUMS.txt` | SHA-256 checksums for every tracked file. |

---

## Quick Verification (No Recompilation Required)

```bash
sha256sum -c SHA256SUMS.txt
python gen_tables_and_figs_v57.py
```

---

## Full Build & End-to-End Rerun (GCC 16.2 + AVX2)

### 1. Compile the 8 shared libraries (timed and `-DMEASURE` builds)

```bash
for cfg in "2 122 0 2" "3 123 0 3" "6 126 0 6" "6 256 1 256"; do
  set -- $cfg
  F="-O3 -mavx2 -ffp-contract=off -frounding-math -Wall -Wextra -DMEM=$1 -DT_STAGES=$2 -DFLAGLESS=$3"
  gcc $F -shared bench_v57.c -o w57_$4.dll -lm
  gcc $F -DMEASURE -shared bench_v57.c -o z57_$4.dll -lm
done
```

`-frounding-math` is required: Corollary 3 switches `MXCSR` to `FE_UPWARD`, and the flag stops GCC from constant-folding across the rounding-mode change. On Linux, add `-fPIC '-D__declspec(x)='` and replace `QueryPerformanceCounter` with `clock_gettime(CLOCK_MONOTONIC)`.

### 2. Run all benchmarks and audits

```bash
python run_v57_experiments.py all
python gen_tables_and_figs_v57.py
```

The `all` target runs `main 1..3`, `l256 1..3`, `snr`, `tbcc`, `ext`, and `v61`.

### 3. Rebuild the PDFs

```bash
cd paper
tectonic main.tex
tectonic supp.tex
```

---

## Headline Verified Results (Rev61, same-session, 64 states, rank 32 unless noted)

- **Theorem 2 `Dual-QPT-16x2`:** `A*-FP-QPT` cuts eager A* word-median p99 by **10.1×** (`340.2 → 33.7 µs`), max by **15.5×** (`906.4 → 58.6 µs`), and edge tests by **87×** (`390,404 → 4,472`) in less memory (`203.0` vs `249.8 KiB`). `Quad-QPT-8b` reaches `2,858` edges (137× below A*).
- **Heap-free 1021-B `SB-Post-255-QPT`:** `39.1 µs` WM-p99 and `4,636` edges at `L=126`. It strictly beats `SB-Jump-QPT` on 4 states (Bonferroni `[3.0, 8.4] µs`) and 8 states (`[1.4, 6.7] µs`). At flagless `L=256` it reaches `65.5 µs` WM-p99 (9.7× below A*), strictly beating `A*-FP-QPT` (12-contrast Bonferroni `[0.5, 11.6] µs`). In FER it beats exact `L_list=256` SLVD, at 5.2× lower p99 than `L_list=128` (`33.4` vs `175.0 µs` @ 1.5 dB).
- **`BFP-i16` (zero-FP, 40.4 KiB L1D trellis):** `FXP-SB-Post-QPT` reaches **`13.7 µs` median, `35.2 µs` WM-p99, `50.8 µs` max** (lowest max of all decoders) and beats every heap-free binary64 QPT arm (95% CIs `[0.8,4.5]`, `[1.4,4.9]`, `[1.7,5.2] µs`). Paired non-inferiority over 655,360 AWGN words: `n01=85, n10=129`, McNemar `p=0.0032`, one-sided UB95 `−3.04e−5`. It matches binary64 FER under `±20 dB` AGC error, i.i.d. Rayleigh fading, and 16-QAM BICM; under the same conditions static `16y` degrades to `38.23%` / `3.09%` / `2.03%`. `FXP-SB-Post-Nib17` peaks at **`98.0 KiB`** (`L=126`) and **`205.2 KiB`** (flagless `L=256`).
- **Corollary 3 `FE_UPWARD` Jensen-AVX2 certificates:** 0 admissibility violations over 6,799 fallback frames plus 1,492 high-SNR / adversarial frames (1–30 dB). Measured speedups over exact scalar C: 16-knot `6.76 / 58.6 µs` (24.5× / 34.4×), 8-knot `4.69 / 31.1 µs` (35.2× / 64.9×). UER drops 2.7–5.8× at 1.0 dB.
- **End-to-end 2D-SIMD zero-tail TBCC (`L=120`, `R=0.4333`):** Multi-wrap `Dual-QPT` output is 100% bit-exact against QPT-free search. The 64-wrap scan takes `11.4–14.5 µs`. FER is nearly halved vs zero-terminated `(252,104)` at equal `Eb/N0` (`2.81%` vs `5.54%` @ 1.5 dB, `0.46%` vs `1.12%` @ 2.0 dB), and only `2.9/1.3/0.6/0.1` of 64 wraps are searched.
