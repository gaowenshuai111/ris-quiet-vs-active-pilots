# Replication map for Paired Deviations

For the latest CRC Reachability Bounds manuscript (Table III, Tables S34–S35), start at the [new reproduction map](reachability-r1/README.md). The material below is historical.

For Manuscript 32 and Technical Supplement 20, use the [historical reproduction map](rev32/README.md). The table numbers below belong to earlier revisions. This historical index is retained for their archived evidence. The original [GitHub Release](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/paired-deviations-replication), decoder code and raw records are unchanged. Commands below audit recorded outcomes unless explicitly labeled a decoder replay. Timings are host observations; reproducing counts or rescoring outputs does not require reproducing wall-clock durations.

## Exact downloads

Names without a link below are assets of the linked Release. Relative links resolve at the commit of this index. Verify the exact ZIP bytes before unpacking, then use the inner SHA-256 manifests.

| Archive | SHA-256 |
| --- | --- |
| [Survivor_Prefix_Reuse.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/694496f16a460e4ad228829d3fe0e7015bb90e2f/Survivor_Prefix_Reuse.zip) | 702663298bdc7f03b066eef27788180371c5bbb8a7a17124168b3ce5635ba364 |
| [Rapid_D_Alignment.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/694496f16a460e4ad228829d3fe0e7015bb90e2f/Rapid_D_Alignment.zip) | 4f4022d6b51af22536ddf8309a911a93d22cb7c928fbd2e27b4a4a911438183f |
| [Paired_Deviations_Windows_Replication_Results.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Windows_Replication_Results.zip) | 9a09a7dbd69cb0d5dc8644d71f28b8a933633b977b9e991a8bacaecbf76c6800 |
| [Frozen_R3_Confirmation.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r25-replication/Frozen_R3_Confirmation.zip) | 3791ff4a0f282dc66071e77cdf791c38ccb6e45fe9032c50ff5c512e31874c7a |
| [R3_R4_Dyadic_Audit.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r25-replication/R3_R4_Dyadic_Audit.zip) | 5bbef7518964a237854675dee5bcc7eb8a264d17b8cfa82e5716608376378846 |
| Paired_Deviations_Replication.zip | db2c948a7803bf77052fadb3d82e351664a5b516fe9e56d14c4273d63e289fbb |
| Paired_Deviations_Fresh_Seed_Budget.zip | 7bbbfdc07141c53c5eb90b2d1c1c7ce935cc2aded8704271852deaafb928825c |
| [Paired_Deviations_Radius_and_Deadline_Validation.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/8e9f81ee8c70721a27102c38a270ec2e5c9a580c/radius-deadline/Paired_Deviations_Radius_and_Deadline_Validation.zip) | 15a48d4c545f33fdc4114772372362e5edabe5ffb0c00be2c3b0bbe22c6fbc62 |
| [Paired_Deviations_Same_Candidates.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/8c9cd43f4d11902646619b0be7c1213a95e53695/matched-candidates/Paired_Deviations_Same_Candidates.zip) | ea232195f0d30ccb9748379020c7ad25c279f33a2d0e1ffb3ccc26addb413cf3 |
| [Paired_Deviations_Indexed_List_Comparison.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/03bac65bcb45074dcd7437ead1346773376a9460/publication-reproduction/Paired_Deviations_Indexed_List_Comparison.zip) | 65cdca61a8785189a47f7e289b6bbf9e14653d05f39ae5a48032bacf4c4e6821 |
| Paired_Deviations_Decoder_Checks.zip | bc9fd87cf9337864fa36d58749e517a9fa3e627bb6d9f718576ee506f190cee2 |
| Paired_Deviations_Heldout_Policy_Validation.zip | afe0203edee7b0df6b35d17bb9efdb567f4f11e9b2dfa0dd7b90ee96737bc40f |
| Paired_Deviations_Comparative_Validation.zip | bde72748585ba29ecf0bacdc683ad64bc5d1478680995cc80edfdcbc256ce983 |
| Paired_Deviations_Mechanism_and_Deadline_Validation.zip | 65e97af89c9efd7d957b4848eea7c1fd3a2f7a7a270e3e02187520b0b56f830c |
| Paired_Deviations_Reliability_Quantization.zip | 14b33d2e56df8faa887e2b6f713b768b653c79f1220c3c93beb6ed2471158048 |

Nested archive hashes:

| Outer archive | Nested ZIP | SHA-256 |
| --- | --- | --- |
| Heldout Policy Validation | Paired_Deviations_Locked_Policy_Validation.zip | 98d21a3f45d9e94fb54b82e9ad50f37167007111f006ff6e1c46d5d4fbab3499 |
| Heldout Policy Validation | Paired_Deviations_AWGN_Deadline_Integrity.zip | 456ee06e2eeec5405214a61bc267c119f648894a5d0cfac48ec145d4e88d3f94 |
| Comparative Validation | Paired_Deviations_Matched_Integrity.zip | 62a28704a1f569eeccf21a1624bc33eca713cf63513ad3e83a129860fea49ca8 |
| Comparative Validation | Paired_Deviations_Same_Input_Precision.zip | c6687ceb686dc912275981ea903d21eff465c3db4c582be888e07980a10d2988 |

## Survivor-prefix reuse: replication map

[Versioned replication assets](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/prefix-reuse-r25-replication) supplement, not replace, the historical Release. Tables III and S6 are **exploratory**; Tables IV and S7 use separate seeds under a local prospective lock. S8 tests arithmetic, not packet performance. Do not pool the samples.

| Result | Source and checks |
| --- | --- |
| Table III, Fig. 2, S.VII | `Survivor_Prefix_Reuse.zip`: `hold{0,1}.npz` contains all arrivals and the masked soft inputs. `tripleresult{0,1}.npz` stores five methods, not an extra I3-R vector. `src/triple.py:verify` checks equality with I3-R before saving. Seeds 240200/240201 give 1,556/1,551 retries out of 6,912 arrivals each, not the earlier 1,539/1,568. The I2/R3/R4 correct counts are 5,904/5,923/5,925 and 5,926/5,942/5,944. The gains use 96 paired trajectories and four Bonferroni contrasts. |
| S.VII direct reconstruction | `src/audit.py` checks stored results. `src/audit_direct.py` traces all in-radius paths to depth four on these same inputs and checks R2/R3/R4 words and decisions exactly, costs with absolute and relative tolerance 1e-11. There are no omitted cutoff ties here; see `verify_cross_platform.py`. This check is not exact arithmetic. |
| S6 and Fig. 2 | Windows logs `tripletime24025.csv` and `tripletime24026.csv`, 434 rows each. Plot the first process only. Pair arms by process, case and rep, use the median of 100(1−R3/reference) from 31 sweeps, not a ratio of medians. R3 saves 17.2–18.2% vs I3-R, 9.9–12.9% vs I2-R, in these reference builds. No end-to-end claim. |
| Direct AWGN, S.VII | `noise.csv`, `src/stress.py`, `src/reuse.c`. Seed 24031; 128 batches × 512 at each SNR. I2/R3/R4 wrong accepts: 11/18/20 at 0 dB, 1/1/1 at 2 dB. This is not Supplement Table S2. |
| Table IV, S.VIII / S7 | `Frozen_R3_Confirmation.zip`: `confirmation/{PROTOCOL.txt,FREEZE.sha256,RUN.log,summary.json}` and `confirmation/recorded/S/index24/{hold0.npz,hold1.npz,tripleresult0.npz,tripleresult1.npz,tripletimeS.csv}`, replacing S with 361547 or 361548. Both processes regenerate the same 13,824 arrivals (967381042/967381043; 1,523/1,514 final retries). Report R3–R2 delivery contrasts from `report.py`, not the legacy four-contrast debug print. R3 adds 12/10 correct deliveries. Against I3-R the median batch reductions are 18.2/21.6% (Rapid), 20.3/19.0% (Mixed). Shared Linux host, not Windows or a second laboratory. |
| S.IX / S8 | `R3_R4_Dyadic_Audit.zip`: `audit/{audit.py,trace.c,results/summary.json,results/packets.jsonl.gz,results/stress.json}`. No decisions changed across the arithmetic variants on the 3,107 exploratory calls. Of ten constructed boundary inputs, the binary64 decoder accepted where exact arithmetic erased in two R3 and four R4 cases. These are counterexamples, not estimates of field prevalence. |
| S.VI / S5 | `Paired_Deviations_Windows_Replication_Results.zip`, `regenerated/full28.csv` and `logs/05_compare_archived.log` vs main replication `principal_experiments/Pinned_Main_Experiments.zip → full28.csv`. Compare Rapid, 0 dB on (trajectory, arm): 96 × 13 = 1,248 aggregate records for eligible/errors/missed. Count shared eligibility once per trajectory: 1,504 of 6,912. `Rapid_D_Alignment.zip`: `mode{0,1,2}.npz` vs `frozen-rapid-d/{eligible_all.u8,prior_word_all.u8}`. Flag/word mismatches are 223/1,060, 12/102 and 0/0. `src/bridge.py` negates pilot eigenvector 4 and then user-factor columns 7 and 11 (one-based). `pinned.npz` fixes the matrices; the adjustments were retrospective. |

Case 0/1 = Rapid/Mixed. Timing arm 1/2/3/4/5/6/13 = I2/R2/R3/R4/I2-R/I3-R/full-walk R3. Each `ns` value is elapsed batch time divided by two calls and the retry count. Five warm-up sweeps precede recorded sweeps. Repeats do not add independent arrivals.

### Read-only recount

From this index directory, set D to an absolute scratch path containing the four ZIPs named in [REUSE_SHA256SUMS.txt](REUSE_SHA256SUMS.txt). Use Python 3.12 with NumPy and SciPy, assertions enabled. The two scripts read ZIPs directly; no C compilation or retiming.

```sh
sha256sum -c SHA256SUMS.txt
D=/absolute/path/to/archives
python audit_reuse.py "$D"
python verify_cross_platform.py "$D/Paired_Deviations_Windows_Replication_Results.zip" "$D/Rapid_D_Alignment.zip" "$D/Survivor_Prefix_Reuse.zip"
```

### Replay, regeneration and new timing

Use a fresh scratch directory, not your archival copy. For Linux use Bash, GCC, unzip, GNU coreutils, taskset, sed, Python, NumPy, SciPy, threadpoolctl and matplotlib. The original Windows instructions in each archive omit the Linux export shim (`-fPIC '-D__declspec(x)='`); the filenames ending in .dll are required by ctypes even on Linux. The following commands use frozen inputs before any timing or regeneration.

```sh
cd "$D"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
unzip -q Survivor_Prefix_Reuse.zip -d index24
unzip -q Rapid_D_Alignment.zip -d align
mkdir paper23
(cd index24 && sha256sum -c SHA256SUMS.txt)
(cd align && sha256sum -c SHA256SUMS.txt)
(
  set -e
  cd index24/src
  gcc -O3 -std=c99 -ffp-contract=off -DDISABLE_COUNTERS -shared -fPIC '-D__declspec(x)=' triple.c -o triple.dll -lm
  python audit.py
  python audit_direct.py
  python metrics.py
  python graph.py  # outputs ../../paper23/speed24.pdf
)
# Optional; replaces noise.csv, the timing CSVs and tripleresult arrays.
(
  set -e
  cd index24/src
  gcc -O3 -std=c99 -ffp-contract=off -DDISABLE_COUNTERS -shared -fPIC '-D__declspec(x)=' reuse.c -o reuse.dll -lm
  python stress.py
  python triplebench.py 24025
  python triplebench.py 24026
)
# Optional; replaces replay arrays and hold files. Do not rebuild pinned.npz.
cp index24/held.py align/src/
(
  set -e
  cd align/src
  gcc -O3 -shared -fPIC '-D__declspec(x)=' lazy28.c -o lazy28.dll -lm
  python report23.py
  python replay23.py 2 1 0
  python report23.py
  python held.py
)
```

The Linux replay of the archived data matched Table III and the direct Gaussian counts, and reproduced the S5 mismatch counts using the pinned factors. Freshly regenerated soft arrays may differ in low bits. Timing reruns replace, not reproduce, the original Windows measurements.

### Frozen follow-up and exact audit

Place the two new ZIPs beside the original `Survivor_Prefix_Reuse.zip` and `Rapid_D_Alignment.zip` in D. The SHA-256 of `confirmation/FREEZE.sha256` is `5d0329ead16ed50d4889a8d1fc75c7475bdb25d5f81895dae40b08969ccc4383`. This is an internal lock, not a third-party timestamp. In a new extraction:

```sh
cd "$D"
unzip -q Frozen_R3_Confirmation.zip
unzip -q R3_R4_Dyadic_Audit.zip
(
  set -e
  cd confirmation
  sha256sum -c SHA256SUMS
  sha256sum -c FREEZE.sha256
  python report.py recorded
  bash replay.sh
  # Optional regeneration and timing (requires no existing work/):
  # bash run.sh
  # python report.py work
)
(
  set -e
  cd audit
  sha256sum -c SHA256SUMS.txt
  python audit.py ../Survivor_Prefix_Reuse.zip rerun
  cmp results/summary.json rerun/summary.json
  cmp results/stress.json rerun/stress.json
  zcmp results/packets.jsonl.gz rerun/packets.jsonl.gz
)
```

## Results, source records, and checks

Run each command from the parent directory of the named script. In an extracted ZIP, use `sha256sum -c SHA256SUMS.txt` where supplied, before any rerun.

- **Main Table I (event budget):** Fresh Seed Budget, `evaluation/outcomes.csv.gz` and `evaluation/summary.json`. Run `python check_packet_results.py evaluation`. For the four 512-event timing ratios, use `evaluation/timing.csv` and `repeat/timing.csv`; run `python check_packet_results.py evaluation` and `python check_packet_results.py repeat` from the archive root. Within each cohort and sweep, normalize each arm's elapsed nanoseconds by `calls * packets`, take tagged L32 / P8, then take the median of the 15 paired ratios. The results are recorded at `cohorts.<cohort>.comparisons.512.L32tag_to_P8_time_paired` in each run's `summary.json`: Rapid/Mixed **0.871440 / 0.738217** initially and **0.826746 / 0.874912** on repeat. These are archived batch timings, not time-budget results.
- **Main Table II (same radius):** Radius and Deadline Validation, `same-radius/{results,repeat}/` with packet and timing CSVs and summaries. In `same-radius/`, run `python verify.py results repeat` and `python paired_counts.py results`. For the retrospective deadline intervals, run `python paired.py /path/to/Paired_Deviations_Heldout_Policy_Validation.zip` in `deadline-intervals/`.
- **Main V-C (same candidate set):** Same Candidates, `{results,repeat}/membership.csv`, `packet.csv.gz`, and `timing.csv` in each run directory. Run `python verify.py results repeat` and `python timing_dispersion.py`. The latter only reads preserved timings.
- **Main V-C (three-arm indexed-list comparison):** [Indexed List Comparison](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/03bac65bcb45074dcd7437ead1346773376a9460/publication-reproduction/Paired_Deviations_Indexed_List_Comparison.zip), `{first,repeat}/{membership.csv,packet.csv.gz,timing.csv,summary.json}`. Unpack and run `sha256sum -c SHA256SUMS.txt` and `python src/verify.py first repeat`. For comparison to the original two-arm archive, pass `--published /path/to/extracted/Same_Candidates`. The two lists emit the same ordered candidate stream and each arm returns identical words, status and stored costs on the same 3,107 final calls; 604 return before fallback. The indexed list builds its tournament trees inside the clock. Median paired wall-time ratios indexed/P8 are 1.232/1.227 (Rapid) and 1.225/1.205 (Mixed), first/repeat. This is a rereplay of the same frozen inputs, not the wider same-radius or deadline comparison. The index adds 14,328 bytes of declared array workspace in this build (not measured peak memory).
- **Main V-A (tag/direct CRC):** Decoder Checks, `ablation/out/{audit,timing}.csv` and `ablation/repeat/timing.csv`. For decoder replay (not necessary to read the recorded timings), run `sh build.sh "$S1_C"` in `ablation/` with `S1_C` pointing to pinned S1's `lazy28.c`, then `OPENBLAS_NUM_THREADS=1 python3 run_ablation.py "$FIXTURES/soft.f64le" "$FIXTURES/truth.u8" --out rerun` using this supplement's frozen Linux Rapid-D fixtures.
- **Supplement Table S1 and calibration Table S4:** Heldout Policy Validation → Locked Policy Validation ZIP. Raw records: `{calibration,validation,validation-repeat}/{timed_eligible,reference_arrivals}.csv.gz`; also `calibration/summary.json` and `FROZEN_SELECTION.json`. Run `python audit.py calibration validation validation-repeat`; `python contrasts.py validation validation-repeat` rebuilds the paired effects. The [calibration CSV](calibration.csv) is the presentation aggregate of those existing records; counts repeat the same arrivals across nine sweeps.
- **Supplement Table S2 (two SNRs, two deadline values, two processes):** Heldout Policy Validation → AWGN Deadline Integrity ZIP, `primary/*.npz`, `repeat/*.npz` and `results/cells.csv`. The displayed table uses the pooled strict endpoint, excluding the result-log copy. It uses 65,536 arrivals at each SNR and repeats the same inputs. The audited aggregation is [awgn_strict.csv](awgn_strict.csv); [awgn_copy.csv](awgn_copy.csv) is the separate post-copy sensitivity. Run the read-only command below to regenerate both.
- **Supplement S.III (untimed mixture calculation):** Comparative Validation → Matched Integrity ZIP, `awgn/awgn_*dB.csv` and `results/matched.csv`. These are 524,288 arrivals per SNR with the original direct-candidate-CRC list and no time budget. They are not rows of Table S2. See [matched_untimed.csv](matched_untimed.csv) and the command below. The p99 latencies omitted from the expanded Table S2 remain in AWGN Deadline Integrity `results/cells.csv`. The observed deadline cost crossings are checked by [risk-tradeoff/price.py](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/tree/c256598a08c28693701cb3f4f2b60b1f94033465/risk-tradeoff) using its pinned README and those held-out bundle inputs.
- **Supplement Table S3 (arithmetic):** Comparative Validation → Same Input Precision ZIP. Inputs: `frozen/inputs.npz`; results: `results/packet-audit.csv` and `results/summary.json`. The table uses `dyadic-original-IQ` as the reference. Optional deterministic replay: `OPENBLAS_NUM_THREADS=1 python3 precision.py run frozen rerun`; compare files in `results/` and `rerun/`. The separate Reliability Quantization ZIP covers quantization, not the fixed-I/Q arithmetic comparison in Table S3. The 3,041 link inputs are 1,504 Windows-regenerated plus 1,537 Linux-regenerated Rapid-D final retries; compare binary64 and exact arithmetic within each cohort, on identical stored I/Q. This is a separate dataset from the 3,107 fresh-seed Rapid/Mixed final calls (1,539 + 1,568) in the same-candidate and same-radius checks.
- **22,198 CRC comparisons on changed prefixes:** Mechanism and Deadline Validation, `changed-prefix/summary.json` and `changed-prefix/witness.py`. In `changed-prefix/`, with NumPy, run `OPENBLAS_NUM_THREADS=1 python3 witness.py recomputed.json /path/to/fresh/rapid-fresh /path/to/fresh/mixed-fresh` and compare `recomputed.json` to `summary.json`.
- **Receiver/model and original platform notes (Supplement S.I):** main Replication ZIP, nested pinned S1 in `principal_experiments/`. Follow S1's `READ_ME_FIRST.txt`; pilot construction is in `ris_model.py`, frame and posterior logic in `protocol_review.py`, and the W frontend in `merge26.py`. Data replay metadata and offsets are also indexed by the Followup Experiments asset listed on the Release. For the residual dimension, `run_revision.py:phase_for` applies two-bit phase quantization to the relaxed design; `protocol_review.py:residual_basis` retains the trailing eigendirections of the resulting pilot-domain desired-signal covariance after keeping the leading modes that reach 99.99% of its trace. In the archived 64-pilot configuration six leading modes reach that threshold, leaving 58 residual coordinates. This is not a null-space or relaxed-rank calculation; the relaxed power solver allocates positive power to eight of eleven design modes.

The following audit reads the existing archives, checks the pinned outer/inner hashes, and recomputes the recorded AWGN aggregates in a new output directory (Python and NumPy required). It does not simulate, time, tune, or modify a decoder.

```sh
mkdir awgn-recount
cd awgn-recount
python ../audit_recorded_awgn.py /absolute/path/Paired_Deviations_Heldout_Policy_Validation.zip /absolute/path/Paired_Deviations_Comparative_Validation.zip
```
