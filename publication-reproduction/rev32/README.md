# Replication map: Manuscript 33 / Technical Supplement 21

[Revision 32 release](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/prefix-reuse-r32-replication) · [Historical index pinned to Revision 25](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/blob/dab3ad51b45919701ffae01e6760ee8b25228ee3/publication-reproduction/README.md)

This map uses the table numbers of Manuscript 33 and Supplement 21, unchanged from Manuscript 32 and Supplement 20. It publishes reproduction materials only. The archived experiments and original tags are unchanged. Supplementary diagnostic records have been added as a separate archive. Recounting timing logs checks reported counts and statistics; it does not reproduce wall-clock performance or validate a deployed receiver.

| Manuscript 33 / Supplement 21 | Earlier numbering | Evidence |
| --- | --- | --- |
| Table I, S7 | Table IV, S7 in Rev25 | Original prospectively locked Linux simulation, `Frozen_R3_Confirmation.zip`. The 13,824 arrivals use separate seeds from development. |
| Table II, S12–S13 | Table V, S12–S13 in Rev31 | The Windows QPC final-retry records in the new release. These are interleaved repeated calls, not independent arrivals, cold-cache tests, or end-to-end latencies. |
| S10 | S10 in Rev31 | Windows grouped-heap reconstruction batch records, including both indexed baselines. Use the final recorded CSVs rather than preliminary diagnostic totals. |
| S9 | S9 in Rev32 | Retrospective paired direct-AWGN transition audit at 0 and 2 dB; original simulated inputs, no new validation sample. |
| S11 | S11 in Rev29/31 | Same archived Linux sweeps as Table I, retrospectively comparing R3 with and without the shortcut. Not a new timing test or a frozen primary endpoint. |
| S14 | Rev31 eight-state transfer appendix | Windows eight-state `(15,17)` octal code aggregate sweeps. The historical `(13,15)` eight-state asset is a different test. |
| S8 / S15–S17 and Fig. S2 | S8 / earlier main Tables I–III and Fig. 2 | R3/R4 dyadic audit; historical fixed-work, same-radius and exploratory depth results. See the pinned historical index. |

## Exact downloads

| Asset | SHA-256 |
| --- | --- |
| [Paired_Deviations_Rev32_Windows_Reproduction.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r32-replication/Paired_Deviations_Rev32_Windows_Reproduction.zip) | `9b40c85018160b8d45c8d078314279fe632da6bef3fc3e2396dce1904eb62b2b` |
| [Paired_Deviations_Windows_Preliminary_Diagnostics.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r32-replication/Paired_Deviations_Windows_Preliminary_Diagnostics.zip) | `6923ab7e49744da734c1c77cd6395e25fa780e2fdf84afe91257634a9cd5bf35` |
| [Rev26_Paired_AWGN_Audit.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r32-replication/Rev26_Paired_AWGN_Audit.zip) | `ee065390cb3eecaf695497f7076efb3c0b057813ba11bee5580ff119fea5b490` |
| [Rapid_D_Alignment.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/694496f16a460e4ad228829d3fe0e7015bb90e2f/Rapid_D_Alignment.zip) | `4f4022d6b51af22536ddf8309a911a93d22cb7c928fbd2e27b4a4a911438183f` |
| [Frozen_R3_Confirmation.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r25-replication/Frozen_R3_Confirmation.zip) | `3791ff4a0f282dc66071e77cdf791c38ccb6e45fe9032c50ff5c512e31874c7a` |
| [Survivor_Prefix_Reuse.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r25-replication/Survivor_Prefix_Reuse.zip) | `702663298bdc7f03b066eef27788180371c5bbb8a7a17124168b3ce5635ba364` |
| [R3_R4_Dyadic_Audit.zip](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r25-replication/R3_R4_Dyadic_Audit.zip) | `5bbef7518964a237854675dee5bcc7eb8a264d17b8cfa82e5716608376378846` |

Verify archive bytes before extraction, then check the packaged manifest. The [complete Release manifest](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/prefix-reuse-r32-replication/SHA256SUMS_ALL.txt) covers all three downloadable ZIP assets. The original `SHA256SUMS.txt` is a Windows-only manifest retained for compatibility. Timing scripts separate an archived-log recount from any new hardware timing.

## Windows tables II, S10, S12–S14

After extracting the ZIP, run `python recount.py --check` from its root (Python and NumPy). See its README for a separately labeled fresh replay and its pinned inputs.

Table II and S12 use a strict cutoff: `ticks * 1_000_000 < cutoff_us * frequency` with integer ticks. Each method has 19,284 Rapid and 19,308 Mixed primary final calls per process over 12 sweeps; these are repeated measurements on 1,607 and 1,609 retries. At 15 µs, Rapid process 2 yields 6,938 / 6,944 / 6,937 timely correct results for R3 / I3-R / I3-Lazy. Earlier receiver work is not included. S13 uses all final-call times and linearly interpolated empirical p99. S10 pairs methods within the same case, block and sequence; compute the median of paired fractional savings, not a ratio of medians. The eight-state timing records contain per-sweep aggregate hardware measurements and do not establish per-packet latency.

## Preliminary Windows diagnostic pass (separate from the timing tables)

The diagnostic ZIP supplies the original frozen and sensitivity first pass that prompted the reruns described in Supplement S.XI. It contains two byte-identical batch CSVs and eight complete numeric QPC timing traces, with non-timing data omitted and a source-hash list. The recorded first-pass frozen-Rapid process-1 medians were 3.5615 µs (R3), 4.2534 µs (I3-R) and 12.1605 µs (I3-Lazy). This is a descriptive anomaly with no diagnosed cause, not an effect estimate or a new timing measurement.

Verify the ZIP, extract it into a fresh directory and run `python recount.py --check` (Python + NumPy). The existing Windows reproduction ZIP still supplies the final reported rows. Do not pool the passes or substitute preliminary counts for Table S10. The frozen Linux comparison is unaffected.

## Paired Gaussian transitions (S9)

Download the two checksum-pinned archives `Rev26_Paired_AWGN_Audit.zip` and `Survivor_Prefix_Reuse.zip`. Put the latter beside the extracted `awgn` directory. Recount using Python 3.12+, NumPy, SciPy and GCC (keep assertions enabled):

```sh
cd awgn
sha256sum -c SHA256SUMS.txt
OPENBLAS_NUM_THREADS=1 python verify_awgn.py ../Survivor_Prefix_Reuse.zip rerun
cmp recorded/paired_by_batch.csv rerun/paired_by_batch.csv
cmp recorded/outcomes_0dB.u8 rerun/outcomes_0dB.u8
cmp recorded/outcomes_2dB.u8 rerun/outcomes_2dB.u8
```

The script checks the original input archive, direct CRC and archived margins before emitting paired transitions; compare the numerical `counts` field in the two JSON summaries if runtime-version metadata differs. Modes I2/R3/R4 are evaluated on the same packets. Each SNR uses 65,536 simulated packets. Nothing is retimed.

## Frozen Linux Table I/S7 and within-R3 S11

Use the original archive's `confirmation/PROTOCOL.txt`, `confirmation/FREEZE.sha256`, `confirmation/RUN.log` and `confirmation/recorded/{361547,361548}/index24/` records. The [pinned earlier index](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/blob/dab3ad51b45919701ffae01e6760ee8b25228ee3/publication-reproduction/README.md#survivor-prefix-reuse-replication-map) gives the full Table I/S7 replay and exact arithmetic commands with the prior numbering. The secondary R3-versus-R2 recovery differences remain +12 Rapid and +10 Mixed. Do not substitute Windows timings for the frozen Table I result.

To recount Table S11 without extracting or retiming the pinned archive, use Python 3.11 or newer:

```sh
python recount_s11.py /path/to/Frozen_R3_Confirmation.zip > s11_recount.json
cmp s11_expected.json s11_recount.json
```

The recount checks the archive SHA-256 internally and pairs modes 3 (reuse) and 13 (full prefix walk) within each of the 31 sweeps per cohort/process. It reproduces the median, quartiles, and number of faster sweeps.

The Windows companion and the Linux ablation above are not substitutes for an end-to-end system benchmark. A lower median does not imply more correct returns by every cutoff.
