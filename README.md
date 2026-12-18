# CRC-Constrained Traceback With Homomorphic Quotient Trellises, Zero-Net-Memory Bounds, and a One-Kibibyte Postorder Index

**Current Submission Package: Manuscript Rev60 / Technical Supplement Rev48**

This repository contains the complete, self-contained C source, multi-process experimental scripts, raw measurement archives, and LaTeX manuscript files reproducing every table, figure, statistical test, and exactness audit in the paper.

> **Historical archives:** All earlier exploratory, fixed-depth RIS-link, and Rev25–Rev47 artifacts remain permanently preserved in this repository's Git tags and [GitHub Releases](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases) (e.g., `paired-deviations-replication`, `prefix-reuse-r25-replication`, `prefix-reuse-r32-replication`, and commit `f61d79b`). Obsolete working-tree copies have been removed from `main` to keep the submission tree clean and directly auditable.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `bench_v57.c` | Standalone C implementation of all 25 exact `binary64` decoders (Theorem 2 branchless AVX2 `Dual-QPT-16×2` + Corollary 2 4-bit nibble-compressed `Dual-QPT-Nib` @ 52/117 KiB & all-16-bit `Quad-QPT-Nib` @ 104/234 KiB via `go60_qpt_pareto`), tie-safe 7-bit-LLR `int16` L1D-resident decoders (`40.4 KiB` trellis; `150.5 KiB` 8-bit `go56_fxp` and `<98 KiB` 4-bit nibble `go60_fxp_nib`), scalar & Corollary 3 register-only Jensen-AVX2 Prop. 9 Log-MAP (`go59_forney`, `go60_forney_avx2`: 32–36× speedup), exact $L_{\rm list}$-SLVD (`go59_slvd_list`), and TBCC wrap-pruning front-end (`go57_tbcc`). |
| `run_v57_experiments.py` | Full 3-OS-process randomized timing harness (`L ∈ {122, 123, 126}` × ranks 16/32 + flagless `L=256` rank 32 + 3-mode 7-bit-LLR `int16`), exact $2^{\pm 830} / 10^{\pm 250}$ homogeneity audit, $2^{-10}$ rounding audit, 655,360-word SNR sweep with paired McNemar non-inferiority & Prop. 9 certificates, TBCC front-end (`tbcc`), Prop. 9 mismatch & external $L_{\rm list}$-SLVD (`ext`), and Corollary 2–3 Jensen-AVX2 / Quotient Pareto audit (`v60`). Automatically saves `.npz` outputs into `data/`. |
| `gen_tables_and_figs_v57.py` | Rebuilds all main tables (Tables II–V), Supplement tables (Tables S2–S3), 4000-replicate simultaneous 95% Bonferroni CIs, paired McNemar + exact Clopper–Pearson non-inferiority (Table S5), TBCC/mismatch/SLVD/Jensen-AVX2/Quotient-Pareto summaries (Table S6), and Figs. 3–4 directly from `data/v*.npz` into `paper/`. |
| `margin.ps1`, `forest.py` | Second-match margin audit (Table S4) and 10,000-forest flagless postorder structural verification (Supplement S.III). |
| `data/` | Complete raw 3-process `.npz` archives (`v57_m{2,3,6}_r{16,32}_rep{1..3}.npz`, `v57_fxp_r{16,32}_rep{1..3}.npz`, `v57_L256_rep{1..3}.npz`, `v57_snr_sweep.npz`, `v57_tbcc.npz`, `v59_forney_ext.npz`, `v60_innovations.npz`). |
| `paper/` | Compiled PDFs (`Paired_Deviations_Manuscript_60.pdf`, `Paired_Deviations_Technical_Supplement_48.pdf`) and full LaTeX build sources (`main.tex`, `methods.tex`, `supp.tex`, `refs.tex`, `font.tex` with self-contained Tectonic TeX Gyre Termes OTF fallback, generated `.tex` tables, and PDF figures). |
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
*(The `all` target runs all 3-process benchmarks, `snr`, `tbcc`, `ext`, and `v60`.)*

### 3. Rebuild the manuscript and supplement PDFs

```bash
cd paper
tectonic main.tex
tectonic supp.tex
```

---

## Headline Verified Results (Rev60)

- **Best-first & Quotient Pareto (`A*-FP-QPT`, Theorem 2 & Corollary 2):** Cuts 64-state rank-32 eager A* word-median p99 by **10.5×** (`417.1 → 39.7 µs`), max by **19.5×** (`1311.2 → 67.3 µs`), and edge tests by **87×** (`390,404 → 4,472`) in less peak memory (`203.0` vs. `249.8 KiB`). Corollary 2's 4-bit nibble compression cuts `L=256` peak RAM by `113 KiB` (`432.0 → 319.0 KiB`), while all-16-bit `Quad-QPT-Nib` cuts worst-case nodes **31%** (`174`/`282`) and edges to `3,229` (**121×** below A*; `Quad-QPT-8b`: **`2,858` edges = 137× below A*** and `88.4 µs` `L=256` WM-p99).
- **Heap-free 1-KiB postorder (`SB-Post-255-QPT`, 1021 B) & external $L_{\rm list}$-SLVD:** Minimizes worst-case edge count among all heap-free QPT decoders (`4,636` at `L=126`, `11,777` at flagless `L=256`—29% below `A*-FP-QPT`, `98.4 µs` WM-p99, **9.4×** below A*), strictly beats `SB-Jump-QPT` at 4 states (`Bonf [1.3, 12.7] µs`), and without Tier-3 cuts `L=256` `SB-Jump` WM-p99 from `208.0` to `135.8 µs` inside `187 KiB`. Externally (`data/v59_forney_ext.npz`, $N=8192$/point), rank-32 `SB-Post-255-QPT` beats exact $L_{\rm list}=256$ SLVD in FER across `1.5–2.5 dB` (`5.00%/0.93%/0.11%` vs. `6.76%/1.53%/0.17%`) while running **5.0× faster** at p99 than $L_{\rm list}=128$ SLVD (`52.6` vs. `265.0 µs` at `1.5 dB`; `47.4` vs. `159.5 µs` at `2.0 dB`; `27.2` vs. `48.1 µs` at `2.5 dB`).
- **Zero-FP 7-bit-LLR `int16` L1D-resident decoders (`FXP-SB-Post-QPT` & `<98 KiB` `FXP-SB-Post-Nib`):** With tie-safe Tier-1 $B_8$, `FXP-SB-Post-QPT` (`40.4 KiB` trellis, `150.5 KiB` peak) attains **`14.5 µs` median** and **`46.9 µs` WM-p99** (strictly beating `SB-Post-255-QPT` by `4.2 µs`, 95% CI `[1.2, 6.5] µs`; `2.81–3.17 µs` mean at $E_b/N_0 \ge 4.0\text{ dB}$), with proved non-overflow (`[-5544, +5544] << INF16=28000`) and paired McNemar non-inferiority over 655,360 words ($\Delta\mathrm{FER} = -6.71\times10^{-5}$, one-sided 95% UB $-3.04\times10^{-5} < 0$; exact Clopper–Pearson UB95 $+7.62\times10^{-6}$ over 393,216 zero-error words at $\ge 3.5\text{ dB}$). Corollary 2's 4-bit nibble-compressed `FXP-SB-Post-Nib` shrinks total peak working memory to **`98.0 KiB`** (`+3.0 KiB` over no-QPT `Post-255`) while keeping `14.5 µs` median, `54.3 µs` WM-p99 (`1.97×` faster), and `90.0 µs` max (`4.0×` faster).
- **Register-Only Jensen-Convex AVX2 Bayes–Forney UER certificates (Proposition 9 & Corollary 3):** Cuts low-SNR UER by **2.7×–5.8×** (`46 → 17 / 8` at 1.0 dB; `16 → 7 / 4` at 1.5 dB; `3 → 0` at 2.5 dB) with zero uniform-syndrome assumptions. Corollary 3's 16-knot register-only AVX2 kernel (`go60_forney_avx2`, zero `exp/log`, zero table loads) achieves **0/6,799** admissibility violations while cutting Supercode **35.5×** (`189.5 → 5.34 µs`, `≤0.022 µs` amortized at `4.0 dB`) and Quotient-16 **31.8×** (`2320.4 → 72.93 µs`, `≤0.31 µs` amortized at `4.0 dB`) with identical UER (`7`/`6` at `1.5 dB`); across $\pm 2\text{ dB}$ SNR mismatch, UER stays $\le 7$ at `1.5 dB` (`0` at `2.5 dB`) with Quotient-16 saving `293–596` false erasures under `+1–+2 dB` overestimation.
- **Zero-tail TBCC wrap-pruning front-end (`go57_tbcc`, `data/v57_tbcc.npz`):** On 64-state $L=120, K_{\rm info}=104$ (CRC-16, 0 tails), 2-pass 7-bit-LLR `int16` AVX2 WAVA gives a `4.85–5.14 µs` Tier-0 exit (93.9% pass at 4.0 dB), and on CRC failures a 64-wrap scan (`49.3–53.1 µs`) prunes `67.7%–71.6%` of starting wraps (`18.2–20.7/64` candidate wraps across $E_b/N_0 \in [1.5, 4.0]\text{ dB}$, $N=2048$/point).
