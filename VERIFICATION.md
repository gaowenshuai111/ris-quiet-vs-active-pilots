# Manuscript verification notes

This note records technical checks across revisions for *CRC-Guided Paired Deviations in Short Convolutional Decoding: A Four-State Study*. It does not replace the archived implementation, experimental data, or any checksums.

## Current matched-radius and deadline checks

The [pinned reproduction ZIP](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/8e9f81ee8c70721a27102c38a270ec2e5c9a580c/radius-deadline/Paired_Deviations_Radius_and_Deadline_Validation.zip) contains the locked same-radius comparison, raw outcomes and timing sweeps, an independent geometry and counting audit, and the trajectory-level reanalysis of the previously archived deadline runs. It neither changes the original Release nor reruns the historical deadline experiment.

## CRC candidate bounds and ties

Let `B_r` be the r-th smallest finite single-merge gap, `n_r` the number of finite winner gaps at or below it, and `T_r` the retained later-deviation positions (zero-indexed). Fixed-seed search retains r positions for pairs, but **not** just r singles if a tie straddles the cutoff. Before CRC-based stopping or pruning, the geometric pools contain at most:

- Single-deviation gate: `1 + n_r` words, including the winner.
- Fixed-seed paired search: `1 + n_r + sum(t for t in T_r)` words, including the winner.

These are word-count bounds, not counts of tag comparisons or estimates of wrong-delivery probability. Equal incoming costs prefer the smaller predecessor index. Equal-cost singles prefer smaller time indices. Retained seeds break gap ties in decreasing time index. A pair replaces an incumbent only at strictly lower cost. The coverage and ordered-list arguments use exact arithmetic and the supplied metric; they are not claims of globally optimal reception.

### Reproduce the tie recheck

From the directory containing `count_ties32.py` and the included C files in [Paired_Deviations_Tie_Checks.zip](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/ddd24820169dae53a0b8c0e0dc504cbf97f7ddf1/Paired_Deviations_Tie_Checks.zip), run with Python, NumPy and GCC:

```sh
OPENBLAS_NUM_THREADS=1 python count_ties32.py > tie_recheck.json
```

At r = 4, 8, 12 and 16, each variant matched its **own** direct-CRC reference on all 257 inputs (1,028 each). Fixed-seed and expansion outputs differed in two r = 4 cases. These are synthetic tests, not measured radio traffic.

## Paired wrong accepts in direct AWGN

The [reliability and quantization supplement](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Reliability_Quantization.zip) provides the matched outcomes used to independently recompute the exact paired McNemar tests. There are 524,288 transmitted packets per point; the Holm family below consists of the four wrong-accept comparisons.

| Es/N0 (dB) | P8 wrong accept only | L32 wrong accept only | Holm-adjusted p | P8 correct deliveries | L32 correct deliveries |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 65 | 1.2923926e-11 | 88,312 | 111,686 |
| 1 | 2 | 40 | 1.2332748e-9 | 292,263 | 334,942 |
| 2 | 3 | 6 | 1 | 470,272 | 492,222 |
| 3 | 0 | 0 | 1 | 519,557 | 522,739 |

At 1 dB, the algorithms differ by 42,679 correct deliveries. This is not an equal-delivery reliability comparison; nor do the last two tests establish equality or say anything directly about service-level error rates.

## Timing provenance

The earlier Windows decoder-only timing figure uses the archived Windows Rapid-C decoder benchmark. For the later optimized list, see the [stronger list baseline](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Stronger_List_Baseline.zip) and the [matched six-arm outcomes](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Delivery_and_Search_Diagnostics.zip). See the [repeat and classification audit](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Interpretation_Audit.zip) for the raw repeated sweeps and overlap counts. None of the decoder-only times measures receiver end-to-end throughput.
