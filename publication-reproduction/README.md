# Replication map for Paired Deviations

This index covers the current four-state manuscript and supplement. The original [GitHub Release](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/paired-deviations-replication), decoder code and raw records are unchanged. Commands below audit recorded outcomes unless explicitly labeled a decoder replay. Timings are host observations; reproducing counts or rescoring outputs does not require reproducing wall-clock durations.

## Exact downloads

Names without a link below are assets of the linked Release. Relative links resolve at the commit of this index. Verify the exact ZIP bytes before unpacking, then use the inner SHA-256 manifests.

| Archive | SHA-256 |
| --- | --- |
| Paired_Deviations_Replication.zip | db2c948a7803bf77052fadb3d82e351664a5b516fe9e56d14c4273d63e289fbb |
| Paired_Deviations_Fresh_Seed_Budget.zip | 7bbbfdc07141c53c5eb90b2d1c1c7ce935cc2aded8704271852deaafb928825c |
| [Paired_Deviations_Radius_and_Deadline_Validation.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/8e9f81ee8c70721a27102c38a270ec2e5c9a580c/radius-deadline/Paired_Deviations_Radius_and_Deadline_Validation.zip) | 15a48d4c545f33fdc4114772372362e5edabe5ffb0c00be2c3b0bbe22c6fbc62 |
| [Paired_Deviations_Same_Candidates.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/8c9cd43f4d11902646619b0be7c1213a95e53695/matched-candidates/Paired_Deviations_Same_Candidates.zip) | ea232195f0d30ccb9748379020c7ad25c279f33a2d0e1ffb3ccc26addb413cf3 |
| [Paired_Deviations_Indexed_List_Comparison.zip](Paired_Deviations_Indexed_List_Comparison.zip) | 65cdca61a8785189a47f7e289b6bbf9e14653d05f39ae5a48032bacf4c4e6821 |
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

## Results, source records, and checks

Run each command from the parent directory of the named script. In an extracted ZIP, use `sha256sum -c SHA256SUMS.txt` where supplied, before any rerun.

- **Main Table I (event budget):** Fresh Seed Budget, `evaluation/outcomes.csv.gz` and `evaluation/summary.json`. Run `python check_packet_results.py evaluation`. For the four 512-event timing ratios, use `evaluation/timing.csv` and `repeat/timing.csv`; run `python check_packet_results.py evaluation` and `python check_packet_results.py repeat` from the archive root. Within each cohort and sweep, normalize each arm's elapsed nanoseconds by `calls * packets`, take tagged L32 / P8, then take the median of the 15 paired ratios. The results are recorded at `cohorts.<cohort>.comparisons.512.L32tag_to_P8_time_paired` in each run's `summary.json`: Rapid/Mixed **0.871440 / 0.738217** initially and **0.826746 / 0.874912** on repeat. These are archived batch timings, not time-budget results.
- **Main Table II (same radius):** Radius and Deadline Validation, `same-radius/{results,repeat}/` with packet and timing CSVs and summaries. In `same-radius/`, run `python verify.py results repeat` and `python paired_counts.py results`. For the retrospective deadline intervals, run `python paired.py /path/to/Paired_Deviations_Heldout_Policy_Validation.zip` in `deadline-intervals/`.
- **Main V-C (same candidate set):** Same Candidates, `{results,repeat}/membership.csv`, `packet.csv.gz`, and `timing.csv` in each run directory. Run `python verify.py results repeat` and `python timing_dispersion.py`. The latter only reads preserved timings.
- **Main V-C (three-arm indexed-list comparison):** [Indexed List Comparison](Paired_Deviations_Indexed_List_Comparison.zip), `{first,repeat}/{membership.csv,packet.csv.gz,timing.csv,summary.json}`. Unpack and run `sha256sum -c SHA256SUMS.txt` and `python src/verify.py first repeat`. For comparison to the original two-arm archive, pass `--published /path/to/extracted/Same_Candidates`. The two lists emit the same ordered candidate stream and each arm returns identical words, status and stored costs on the same 3,107 final calls; 604 return before fallback. The indexed list builds its tournament trees inside the clock. Median paired wall-time ratios indexed/P8 are 1.232/1.227 (Rapid) and 1.225/1.205 (Mixed), first/repeat. This is a rereplay of the same frozen inputs, not the wider same-radius or deadline comparison. The index adds 14,328 bytes of declared array workspace in this build (not measured peak memory).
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
