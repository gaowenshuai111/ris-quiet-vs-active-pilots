# CRC-Constrained Traceback With Homomorphic Quotient Trellises, Zero-Net-Memory Bounds, and a One-Kibibyte Postorder Index

**Current Submission Package: Manuscript Rev57 / Technical Supplement Rev45**

This repository contains the complete, self-contained C source, multi-process experimental scripts, raw measurement archives, and LaTeX manuscript files reproducing every table, figure, statistical test, and exactness audit in the paper.

> **Historical archives:** All earlier exploratory, fixed-depth RIS-link, and Rev25–Rev47 artifacts remain permanently preserved in this repository's Git tags and [GitHub Releases](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases) (e.g., `paired-deviations-replication`, `prefix-reuse-r25-replication`, `prefix-reuse-r32-replication`, and commit `f61d79b`). Obsolete working-tree copies have been removed from `main` to keep the submission tree clean and directly auditable.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `bench_v57.c` | Standalone C implementation of all 25 exact `binary64` decoders (including Theorem 2 `Dual-QPT-16×2` with stride-2 odd-stage lookahead, zero-net-memory `E5M3` floor, 1021-byte postorder index, flagless $L \le 256$ block reordering, competitive $4L$ Tier-2 budgeting, and heap-free QPT-ordered root seeds) plus the zero-FP 7-bit-LLR `int16` L1D-resident decoder (`40.4 KiB` forward trellis). |
| `run_v57_experiments.py` | Full 3-OS-process randomized timing harness (`L ∈ {122, 123, 126}` × ranks 16/32 + flagless `L=256` rank 32 + 7-bit-LLR `int16`), exact $2^{\pm 830} / 10^{\pm 250}$ homogeneity audit, $2^{-10}$ rounding audit, and 655,360-word SNR sweep with paired McNemar non-inferiority and Proposition 9 Supercode / 4-bit Quotient Bayes–Forney UER certificates. |
| `gen_tables_and_figs_v57.py` | Rebuilds all main tables (Tables II–V), Supplement tables (Tables S2–S3), 4000-replicate simultaneous 95% Bonferroni CIs, paired McNemar non-inferiority statistics (Table S5), and Figs. 3–4 directly from `data/v57_*.npz`. |
| `margin.ps1`, `forest.py` | Second-match margin audit (Table S4) and 10,000-forest flagless postorder structural verification (Supplement S.III). |
| `data/` | Complete raw 3-process `.npz` archives (`v57_m{2,3,6}_r{16,32}_rep{1..3}.npz`, `v57_fxp_r{16,32}_rep{1..3}.npz`, `v57_L256_rep{1..3}.npz`, `v57_snr_sweep.npz`). |
| `paper/` | Compiled PDFs (`Paired_Deviations_Manuscript_57.pdf`, `Paired_Deviations_Technical_Supplement_45.pdf`) and full LaTeX build sources (`main.tex`, `methods.tex`, `supp.tex`, `refs.tex`, generated `.tex` tables, and PDF figures). |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in the repository. |

---

## Quick Verification (No Recompilation Required)

Verify file integrity and regenerate all tables, Bonferroni CIs, McNemar non-inferiority tests, and figures directly from the archived `data/v57_*.npz` measurements:

```bash
sha256sum -c SHA256SUMS.txt
python gen_tables_and_figs_v57.py
```

---

## Full Build & End-to-End Rerun (GCC 16.2 + AVX2)

### 1. Compile all 8 standalone shared libraries (timed & `-DMEASURE` builds)

```bash
for cfg in "2 122 0 2" "3 123 0 3" "6 126 0 6" "6 256 1 256"; do
  set -- $cfg
  gcc -O3 -mavx2 -ffp-contract=off -Wall -Wextra -DMEM=$1 -DT_STAGES=$2 -DFLAGLESS=$3 -shared bench_v57.c -o w57_$4.dll -lm
  gcc -O3 -mavx2 -ffp-contract=off -Wall -Wextra -DMEM=$1 -DT_STAGES=$2 -DFLAGLESS=$3 -DMEASURE -shared bench_v57.c -o z57_$4.dll -lm
done
```

*(On Linux, add `-fPIC '-D__declspec(x)='` and replace `QueryPerformanceCounter` with `clock_gettime(CLOCK_MONOTONIC)`.)*

### 2. Run the full 3-process benchmark, exactness audits, and 655,360-word SNR sweep

```bash
python run_v57_experiments.py all
python gen_tables_and_figs_v57.py
```

### 3. Rebuild the manuscript and supplement PDFs

```bash
cd paper
tectonic main.tex
tectonic supp.tex
```

---

## Headline Verified Results (Rev57)

- **Best-first (`A*-FP-QPT`, Theorem 2):** Cuts 64-state rank-32 eager A* word-median p99 by **10.5×** (`417.1 → 39.7 µs`), max by **19.5×** (`1311.2 → 67.3 µs`), and edge tests by **87×** (`390,404 → 4,472`) in less peak memory (`203.0` vs. `249.8 KiB`).
- **Heap-free 1-KiB postorder (`SB-Post-255-QPT`, 1021 B):** Achieves the lowest max edge count of any heap-free QPT decoder (`4,636` at `L=126`, `11,777` at flagless `L=256`—29% below `A*-FP-QPT`), reaches `98.4 µs` WM-p99 at flagless `L=256` (**9.4×** below A*), strictly beats `SB-Jump-QPT` at 4 states (`Bonf [1.3, 12.7] µs`), and beats every non-QPT control across all four codes with strictly positive simultaneous 95% Bonferroni CIs.
- **Zero-FP 7-bit-LLR `int16` L1D-resident decoder (`FXP-SB-Post-QPT`, 40.4 KiB trellis):** Fastest WM-p99 of all heap-free 64-state decoders (`48.8 µs`, `150.7 KiB` peak, `2.8–3.2 µs` mean at $E_b/N_0 \ge 4.0\text{ dB}$), with paired McNemar non-inferiority verified across 655,360 words ($\Delta\mathrm{FER} = -6.71\times10^{-5}$, 95% CI $[-1.11\times10^{-4}, -2.34\times10^{-5}]$, one-sided 95% UB $-3.04\times10^{-5} < 0$).
- **Exact Supercode & 4-bit Quotient Bayes–Forney UER certificates (Proposition 9):** Cuts low-SNR UER by **2.7×–5.8×** (`46 → 17 / 8` at 1.0 dB; `16 → 7 / 4` at 1.5 dB; `3 → 0` at 2.5 dB) with zero unproved uniform-syndrome assumptions; 4-bit quotient certification strictly improves the FER–UER Pareto frontier (112–149 fewer false erasures at matched/lower UER at 1.5 dB).
