# CRC-Constrained Traceback With Homomorphic Quotient Trellises, Zero-Net-Memory Bounds, and a One-Kibibyte Postorder Index

**Current Submission Package: Manuscript Rev59 / Technical Supplement Rev47**

This repository contains the complete, self-contained C source, multi-process experimental scripts, raw measurement archives, and LaTeX manuscript files reproducing every table, figure, statistical test, and exactness audit in the paper.

> **Historical archives:** All earlier exploratory, fixed-depth RIS-link, and Rev25–Rev47 artifacts remain permanently preserved in this repository's Git tags and [GitHub Releases](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases) (e.g., `paired-deviations-replication`, `prefix-reuse-r25-replication`, `prefix-reuse-r32-replication`, and commit `f61d79b`). Obsolete working-tree copies have been removed from `main` to keep the submission tree clean and directly auditable.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `bench_v57.c` | Standalone C implementation of all 25 exact `binary64` decoders (Theorem 2 branchless AVX2 `Dual-QPT-16×2` with stride-2 odd-stage lookahead, zero-net-memory `E5M3` floor, 1021-byte postorder index, flagless $L \le 256$ block reordering, competitive $4L$ Tier-2 budgeting, and heap-free QPT-ordered root seeds), zero-FP 7-bit-LLR `int16` L1D-resident decoder (`40.4 KiB` trellis, `Q4.4` gain 16), exact C Proposition 9 Jacobian Log-MAP (`go59_forney`), exact external $L_{\rm list}$-capped SLVD (`go59_slvd_list`), and zero-tail TBCC wrap-pruning front-end (`go57_tbcc`). |
| `run_v57_experiments.py` | Full 3-OS-process randomized timing harness (`L ∈ {122, 123, 126}` × ranks 16/32 + flagless `L=256` rank 32 + 7-bit-LLR `int16`), exact $2^{\pm 830} / 10^{\pm 250}$ homogeneity audit, $2^{-10}$ rounding audit, 655,360-word SNR sweep with paired McNemar non-inferiority & Prop. 9 certificates, TBCC front-end (`tbcc`), and Prop. 9 C timing / $\pm 2\text{ dB}$ mismatch / external $L_{\rm list}$-SLVD audit (`ext`). Automatically saves `.npz` outputs into `data/`. |
| `gen_tables_and_figs_v57.py` | Rebuilds all main tables (Tables II–V), Supplement tables (Tables S2–S3), 4000-replicate simultaneous 95% Bonferroni CIs, paired McNemar + exact Clopper–Pearson non-inferiority (Table S5), TBCC/mismatch/SLVD summaries (Table S6), and Figs. 3–4 directly from `data/v5*.npz` into `paper/`. |
| `margin.ps1`, `forest.py` | Second-match margin audit (Table S4) and 10,000-forest flagless postorder structural verification (Supplement S.III). |
| `data/` | Complete raw 3-process `.npz` archives (`v57_m{2,3,6}_r{16,32}_rep{1..3}.npz`, `v57_fxp_r{16,32}_rep{1..3}.npz`, `v57_L256_rep{1..3}.npz`, `v57_snr_sweep.npz`, `v57_tbcc.npz`, `v59_forney_ext.npz`). |
| `paper/` | Compiled PDFs (`Paired_Deviations_Manuscript_59.pdf`, `Paired_Deviations_Technical_Supplement_47.pdf`) and full LaTeX build sources (`main.tex`, `methods.tex`, `supp.tex`, `refs.tex`, `font.tex` with self-contained Tectonic TeX Gyre Termes OTF fallback, generated `.tex` tables, and PDF figures). |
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
*(The `all` target runs all 3-process benchmarks, `snr`, `tbcc`, and `ext`.)*

### 3. Rebuild the manuscript and supplement PDFs

```bash
cd paper
tectonic main.tex
tectonic supp.tex
```

---

## Headline Verified Results (Rev59)

- **Best-first (`A*-FP-QPT`, Theorem 2):** Cuts 64-state rank-32 eager A* word-median p99 by **10.5×** (`417.1 → 39.7 µs`), max by **19.5×** (`1311.2 → 67.3 µs`), and edge tests by **87×** (`390,404 → 4,472`) in less peak memory (`203.0` vs. `249.8 KiB`).
- **Heap-free 1-KiB postorder (`SB-Post-255-QPT`, 1021 B) & external $L_{\rm list}$-SLVD:** Minimizes worst-case edge count among all heap-free QPT decoders (`4,636` at `L=126`, `11,777` at flagless `L=256`—29% below `A*-FP-QPT`, `98.4 µs` WM-p99, **9.4×** below A*), strictly beats `SB-Jump-QPT` at 4 states (`Bonf [1.3, 12.7] µs`), and without Tier-3 cuts `L=256` `SB-Jump` WM-p99 from `208.0` to `135.8 µs` inside `187 KiB`. Externally (`data/v59_forney_ext.npz`, $N=8192$/point), rank-32 `SB-Post-255-QPT` beats exact $L_{\rm list}=256$ SLVD in FER across `1.5–2.5 dB` (`5.00%/0.93%/0.11%` vs. `6.76%/1.53%/0.17%`) while running **5.0× faster** at p99 than $L_{\rm list}=128$ SLVD (`52.6` vs. `265.0 µs` at `1.5 dB`; `47.4` vs. `159.5 µs` at `2.0 dB`; `27.2` vs. `48.1 µs` at `2.5 dB`).
- **Zero-FP 7-bit-LLR `int16` L1D-resident decoder (`FXP-SB-Post-QPT`, 40.4 KiB trellis):** Fastest WM-p99 of all heap-free 64-state decoders (`48.8 µs`, `150.7 KiB` peak, faster than `SB-Post-255-QPT` on 82.0% of words, `2.81–3.17 µs` mean at $E_b/N_0 \ge 4.0\text{ dB}$) with proved non-overflow (`[-5544, +5544] << INF16=28000`) and paired McNemar non-inferiority verified across 655,360 words ($\Delta\mathrm{FER} = -6.71\times10^{-5}$, 95% CI $[-1.11\times10^{-4}, -2.34\times10^{-5}]$, one-sided 95% UB $-3.04\times10^{-5} < 0$; exact Clopper–Pearson UB95 $+7.62\times10^{-6}$ over 393,216 zero-error words at $\ge 3.5\text{ dB}$).
- **Exact Supercode & 4-bit Quotient Bayes–Forney UER certificates (Proposition 9):** Cuts low-SNR UER by **2.7×–5.8×** (`46 → 17 / 8` at 1.0 dB; `16 → 7 / 4` at 1.5 dB; `3 → 0` at 2.5 dB) with zero uniform-syndrome assumptions; C Jacobian Log-MAP (`go59_forney`) takes `195.1 µs`/fallback for Supercode ($\le 0.81\text{ µs}$ amortized at `4.0 dB`) and `2.36 ms` for unvectorized Quotient-16; across $\pm 2\text{ dB}$ SNR estimation mismatch, UER stays $\le 7$ at `1.5 dB` (`0` at `2.5 dB`) with Quotient-16 saving `293–596` false erasures under `+1–+2 dB` overestimation.
- **Zero-tail TBCC wrap-pruning front-end (`go57_tbcc`, `data/v57_tbcc.npz`):** On 64-state $L=120, K_{\rm info}=104$ (CRC-16, 0 tails), 2-pass 7-bit-LLR `int16` AVX2 WAVA gives a `4.85–5.14 µs` Tier-0 exit (93.9% pass at 4.0 dB), and on CRC failures a 64-wrap scan (`49.3–53.1 µs`) prunes `67.7%–71.6%` of starting wraps (`18.2–20.7/64` candidate wraps across $E_b/N_0 \in [1.5, 4.0]\text{ dB}$, $N=2048$/point).
