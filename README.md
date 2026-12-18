# CRC-Constrained Traceback With Homomorphic Sparse Quotient Trellises, Zero-Net-Memory Bounds, and a One-Kibibyte Postorder Index

**Current Submission Package: Manuscript Rev64 / Technical Supplement Rev52**

This repository contains the complete, self-contained C source, independent verification oracle, multi-process experimental scripts, raw measurement archives, and LaTeX manuscript files reproducing every table, figure, statistical test, and exactness audit in the paper.

> **Historical archives:** All earlier exploratory, fixed-depth RIS-link, and Rev25–Rev61 artifacts remain preserved in this repository's Git history, tags, and [GitHub Releases](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases). Obsolete working-tree copies are removed from `main` so the submission tree stays small and auditable.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `bench_v57.c` | Standalone C implementation of all 25 exact `binary64` decoders (Theorem 2 branchless AVX2 `Dual-QPT-16x2`; Corollary 2 exact 15-level `Nib17` packing and all-16-bit `Quad-QPT`), Theorem 3 dual-mask ($A_t, L_t$) 12-instruction branchless AVX2 reverse-butterfly sparse-butterfly QPT with Copy-Only Survivor Invariance, sentinel-encoded branchless pool (`pool[0]=0`, `pool[1]=255`, `idx[r][q]`), multi-resolution strided admission, and exact-sized `P=512` `noinline` frames across all five architectures (`A*-FP-SpQPT`, `SB-Jump-SpQPT`, `SB-Post-255-SpQPT`, `FXP-SB-Post-SpQPT`, `FXP-SB-Post-SpNib17`), dyadic block-floating-point 7-bit-LLR `int16` decoders (`BFP-i16`, including flagless `L=256`), exact scalar and Corollary 3 candidate-shifted `FE_UPWARD` Jensen-AVX2 Proposition 9 Log-MAP (`go59_forney`, `go61_forney_avx2`), exact `L_list`-SLVD (`go59_slvd_list`), and the end-to-end 2D-SIMD zero-tail TBCC list decoder (`go61_tbcc_e2e`). |
| `run_v57_experiments.py` | 3-OS-process randomized timing harness (`L ∈ {122,123,126}`, ranks 16/32, flagless `L=256`, `BFP-i16`), `2^±830 / 10^±250` homogeneity audit, `2^-10` rounding audit, 655,360-word SNR sweep with paired McNemar comparison and Proposition 9 certificates (`snr`), TBCC (`tbcc`), mismatch + external SLVD (`ext`), `FE_UPWARD` / Nib17 Pareto / wireless-channel suite (`v61`), and Theorem 3 dual-mask sparse-butterfly / held-out 4096-word validation / exact-sized `P=512` strided-pool ablation (`f64` and `FXP-SpNib17`) / same-depth 8192-word `SLVD-256` / iso-UER suite (`v63`). Writes `.npz` files into `data/`. |
| `gen_tables_and_figs_v57.py` | Rebuilds main Tables II–VI (including `sparse.tex`), Supplement Tables S2–S3, 4000-replicate Bonferroni CIs, and Figs. 3–4 from `data/*.npz` into `paper/`, and prints all summary numbers used in the text and Supplement Tables S5–S9. |
| `oracle_v63.py` | Independent Python/NumPy poisoned-byte reference oracle verifying Theorem 3 residual-budget equivalence (233,664 saturated lane checks), strict feasible equality (133,069 pairs), Claim 3 copy-only survivor invariance (58,208 lane checks), and sentinel-indexed pool lookup equivalence (40,960 checks) across 512 random 10-stage trellises. |
| `margin.ps1`, `forest.py` | Second-match margin audit (Table S4) and 10,000-forest flagless postorder structural verification (Supplement S.III). |
| `data/` | Raw `.npz` archives: `v57_m{2,3,6}_r{16,32}_rep{1..3}`, `v57_fxp_r{16,32}_rep{1..3}`, `v57_L256_rep{1..3}`, `v57_fxp256_rep{1..3}`, `v57_snr_sweep`, `v57_tbcc`, `v59_forney_ext`, `v61_innovations`, `v63_sparse`. |
| `paper/` | Compiled PDFs (`Paired_Deviations_Manuscript_64.pdf`, `Paired_Deviations_Technical_Supplement_52.pdf`) and LaTeX sources (`main.tex`, `methods.tex`, `supp.tex`, `refs.tex`, `font.tex` with Tectonic TeX Gyre Termes fallback, generated tables, figures). |
| `SHA256SUMS.txt` | SHA-256 checksums for every tracked file (LF-normalized). |

---

## Quick Verification (No Recompilation Required)

```bash
sha256sum -c SHA256SUMS.txt
python oracle_v63.py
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
python oracle_v63.py
python run_v57_experiments.py all
python gen_tables_and_figs_v57.py
```

The `all` target runs `main 1..3`, `l256 1..3`, `snr`, `tbcc`, `ext`, `v61`, and `v63`.

### 3. Rebuild the PDFs

```bash
cd paper
tectonic main.tex
tectonic supp.tex
```

---

## Headline Verified Results (Rev64, 64 states, rank 32 unless noted)

- **Theorem 2 `Dual-QPT-16x2`:** `A*-FP-QPT` cuts eager A* word-median p99 by **10.1×** (`340.2 → 33.7 µs`), max by **15.5×** (`906.4 → 58.6 µs`), and edge tests by **87×** (`390,404 → 4,472`) in less memory (`203.0` vs `249.8 KiB`). `Quad-QPT-8b` reaches `2,858` edges (137× below A*).
- **Theorem 3 Dual-Mask (`A_t, L_t`) AVX2 Reverse-Butterfly Sparse QPT, Copy-Only Invariance & Sentinel-Indexed Pool:**
  - Verified independently by `oracle_v63.py` (233,664 saturated checks + 58,208 copy-invariance + 40,960 sentinel-pool checks, 0 violations) and 100% bit-exact across all 14,336 analog words, 2,048 `2^-10`-rounded cases (`f64` and `FXP`), and exact `0.0` dyadic `2^±830` homogeneity.
  - Prunes **73.4%–88.2%** of states (`A_t`) and **95.9%–99.0%** of losing edges (`L_t`), cutting worst-case edges **53%–83%** (`A*-FP-SpQPT`: `2,868` edges at `L=256`, **285×** below A*; `SB-Post-255-SpQPT`: `2,166 / 3,429` edges at `L=126/256`) and binary64 RAM by `38 / 135 KiB` (to `162.9 / 286.7 KiB`, 0 pool skips at `L=256`).
  - At flagless **`L=256, r=32`**, **all five (5/5)** sparse architectures beat dense on both median (`+5.7` to `+11.9 µs`) and WM-p99 point estimates, with strict 6-contrast Bonferroni p99 wins on Main/Val for `A*-FP-SpQPT` (`+5.0 / +7.1 µs`), `FXP-SB-Post-SpQPT` (`+2.0 / +2.9 µs`), and `FXP-SB-Post-SpNib17` (**`+11.3 / +15.8 µs`**).
  - Fused **`FXP-SB-Post-SpNib17`** cuts total peak RAM **below no-QPT `Post-255` (`95.0 / 186.4 KiB`)** to **`83.7 KiB`** (`L=126`, matching dense at WM-p99, Bonf. Val `[-2.79, +0.69] µs`) and **`147.0 KiB`** (`L=256`, **`68.5` vs `79.8 µs`** Main, **`70.0` vs `85.8 µs`** Val).
  - Under exact-sized **`P=512` `noinline` stack frames**, `SB-Post-SpQPT` drops to **`120.9 / 222.7 KiB`** (`-80 / -199 KiB` vs dense), where multi-resolution strided admission slashes contiguous-reverse WM-p99 from `83.0 / 129.9 µs` to **`50.0 / 73.8 µs`** (Bonf. `+33.0 / +56.1 µs`; Val `+35.5 / +54.5 µs`); **`FXP-SpNib17 (P=512 MR)`** fits in **`62.7 / 115.0 KiB`** (`3.2–3.7×` below dense), beating 95-KiB no-QPT `Post-255` by `1.88×` at `L=126` (`50.9` vs `95.7 µs`) and beating 205-KiB dense `FXP-Nib17` at `L=256` (`77.7` vs `79.8 µs`; Val `82.3` vs `85.8 µs`).
  - At `r=16` (`L=126`), all five sparse architectures strictly beat dense at WM-p99 (`+0.70` to `+3.40 µs`); at short-block `L=126, r=32`, `FXP-SpNib17` matches dense while 8-bit sparse trades `1.5–3.3 µs` for `38 KiB` RAM savings.
- **Heap-free 1021-B `SB-Post-255-QPT` & Same-Depth `SLVD-256`:** `39.1 µs` WM-p99 at `L=126` and `65.5 µs` at flagless `L=256` (9.7× below A*, strictly beating `A*-FP-QPT`, 12-contrast Bonf. `[0.5, 11.6] µs`); strictly beats `SB-Jump-QPT` on 4 and 8 states (`[3.0, 8.4]` and `[1.4, 6.7] µs`). On same-depth 8192-word/SNR timing, 84-KiB `FXP-SB-Post-SpNib17` beats `SLVD-256` in FER (`409/6` vs `554/2` @ 1.5 dB, `76/5` vs `125/1` @ 2.0 dB, `8/0` vs `14/0` @ 2.5 dB) at **14.7× / 8.2× lower WM-p99** (`30.7 / 26.0 / 20.0 µs` vs `451.5 / 212.1 / 25.2 µs`), with separate Proposition 9 UER accounting.
- **`BFP-i16` (zero-FP, 40.4 KiB L1D trellis):** Dense `FXP-SB-Post-QPT` reaches **`13.7 µs` median, `35.2 µs` WM-p99, `50.8 µs` max** (lowest max of all decoders, strictly beating every heap-free binary64 QPT arm). Over 655,360 AWGN words (paired McNemar comparison, no prespecified margin): `4001` vs `4045` failures (`n01=85, n10=129`, `p=0.0032`, 0 errors in 393,216 frames at `≥3.5 dB`, Clopper–Pearson UB95 `+7.62e−6`), staying close to binary64 under `±20 dB` AGC, Rayleigh fading, and 16-QAM BICM where static `16y` collapses.
- **Corollary 3 `FE_UPWARD` Jensen-AVX2 UER Certificates & Iso-UER:** 0 admissibility violations over 6,799 fallback + 1,492 high-SNR/adversarial frames (1–30 dB); 16-knot `6.76 / 58.6 µs` (`24.5× / 34.4×`), 8-knot `4.69 / 31.1 µs` (`35.2× / 64.9×`). Iso-UER matching confirms Q16 saves 159 false erasures vs SC at 1.5 dB (FER `1200` vs `1359` at UER `7`), while SC leads at ultra-low 1.0 dB (`3545` vs `3762` at UER `17`).
- **End-to-end 2D-SIMD zero-tail TBCC (`L=120`, `R=0.4333`):** 100% bit-exact multi-wrap `Dual-QPT` with 16-wrap-parallel AVX2 scan (`11.4–13.1 µs`), halving FER at 1.5–2.0 dB vs zero-terminated `(252,104)` while pruning 95.5–99.8% of wraps (trading higher 1.5 dB tail p99 `375.1` vs `31.0 µs`).
