# Paired Deviations and CRC Reachability: replication materials

## Current: CRC Reachability Bounds (Manuscript 47 / Supplement 35)

- [Download the reproduction ZIP](publication-reproduction/reachability-r1/CRC_Reachability_Replication_R1.zip)
- [Checksums and table-by-table instructions](publication-reproduction/reachability-r1/README.md)

The current archive contains the code and recorded data for Table III and Tables S34–S35. Earlier archives and paper files are not bundled. Identical root-level copies of the historical tie, alignment, and survivor-prefix ZIPs have been removed from the working branch; the checksum-pinned downloads in the archived section remain available.

<details>
<summary>Historical Paired Deviations and Survivor-Prefix Reuse experiments</summary>

Code, frozen inputs, and results for *CRC-Guided Deviations With Survivor-Prefix Reuse: A Four-State Study*. Start with the main archive and the checks below. The [public Release](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/paired-deviations-replication) retains the validation bundles.

[Manuscript 33 / Supplement 21 reproduction map](publication-reproduction/rev32/README.md): current table numbers, checksums, and recount commands, including the S9 paired Gaussian audit. The [Revision 32 reproduction release](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/prefix-reuse-r32-replication) contains the Windows timing and eight-state records and the S9 audit, not the paper files.

[Historical table-by-table reproduction index](publication-reproduction/README.md): prior table numbers, archive checksums, calibration, and the complete recorded AWGN grid.

[Historical Revision 25 survivor-prefix release](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/prefix-reuse-r25-replication): the original exploratory Windows logs (Table III and S6), a separate frozen Linux follow-up (Table IV and S7) and the R3/R4 arithmetic audit (S8). The boundary examples show why agreement on the archived inputs is not a universal exact-arithmetic guarantee.

## Main manuscript and technical supplement

| Download | Contents |
| --- | --- |
| [Same-candidate ordering check](matched-candidates/Paired_Deviations_Same_Candidates.zip) | Paired search and a lazy cost-ordered list with identical candidate membership, tie policy, CRC tags and outputs on 3,107 final retries. Includes the locked protocol, short exhaustive tests, per-packet records, raw timing sweeps and their descriptive quartiles. SHA-256: `ea232195f0d30ccb9748379020c7ad25c279f33a2d0e1ffb3ccc26addb413cf3` |
| [Original complete replication ZIP](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Replication.zip) | Pinned main experiments and cutoff/near-tie checks. This archive is unchanged. |
| [Same-radius and deadline checks](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/8e9f81ee8c70721a27102c38a270ec2e5c9a580c/radius-deadline/Paired_Deviations_Radius_and_Deadline_Validation.zip) | Matched $B_8$ ordered-search comparison: source, exhaustive oracle, per-packet paths and wall-clock sweeps; retrospective trajectory intervals on existing deadline traces. SHA-256: `15a48d4c545f33fdc4114772372362e5edabe5ffb0c00be2c3b0bbe22c6fbc62` |
| [Fresh-seed fixed-work control](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Fresh_Seed_Budget.zip) | Locked new seeds, shared CRC-tagged trellis, event-capped P8/P16 and L16/L32, and independent timing. |
| [Held-out policy validation](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Heldout_Policy_Validation.zip) | Pre-test locked policy, independent seeded link cohorts, joint C/W/E and timing tails, fixed-radius seed comparison, and verified geometry counts. SHA-256: `afe0203edee7b0df6b35d17bb9efdb567f4f11e9b2dfa0dd7b90ee96737bc40f` |
| [Mechanism and tagged deadline validation](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Mechanism_and_Deadline_Validation.zip) | Exact CRC product-trellis reference, changed-prefix syndrome checks and repeated tagged-list wall-clock limits. |
| [Comparative validation](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Comparative_Validation.zip) | Measured policy frontier and timing repeats, same-pool seed-order and true-path diagnostics, W/AR and direct-channel controls, same-input precision, and matched-correct-delivery integrity. Includes protocols, code, raw results and checks. SHA-256: `bde72748585ba29ecf0bacdc683ad64bc5d1478680995cc80edfdcbc256ce983` |
| [Wrong-delivery cost and covered-rank audit](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/tree/c256598a08c28693701cb3f4f2b60b1f94033465/risk-tradeoff) | Exact choices as the assumed cost of wrong delivery changes; checks from already archived raw AWGN, held-out and geometry data. |

## Additional and historical checks

These bundles remain available for frozen inputs, secondary checks, and older comparisons. Section numbers in older packages may differ from the current manuscript.

| Download | Contents |
| --- | --- |
| [Decoder checks and frozen inputs](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Decoder_Checks.zip) | Same-candidate CRC ablation, cooperative deadlines, and cutoff audit. Includes the Rapid-C and Rapid-D Linux fixtures used by later tests. |
| [Windows replication and frozen inputs](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Windows_Replication_Results.zip) | Native Rapid-D rerun, Windows/Linux fixed-input equivalence, and the regenerated Windows fixture used by later tests. |
| [Timing and October LoRaIQ replay](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Followup_Experiments.zip) | Native Windows timing repeat and Windows/Linux replay records. The Windows replay matches the archive; timing is run-dependent. |
| [AWGN risk and quantization](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Reliability_Quantization.zip) | Paired CRC wrong-accept counts and fixed-seed versus cutoff-expansion tests at 3, 4, 6 and 8 bits. |
| [Eight-state encoder transfer](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Eight_State_Validation.zip) | Direct-AWGN results and independent references for the octal (13,15) convolutional encoder; not the eight-state predictor. |
| [Stronger L32 baseline](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Stronger_List_Baseline.zip) | Changed-prefix reuse and CRC-tag controls; exact candidate-order comparison and matched decoder timing. |
| [AR retry metric comparison](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_AR_Metric_Comparison.zip) | Matched W/AR search and decoder-only timings. |
| [Delivery and deep-search diagnostics](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Delivery_and_Search_Diagnostics.zip) | All-arrival outcomes, matched six-arm timing and depth-limited attribution. |
| [Interpretation audit and repeat sweeps](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Interpretation_Audit.zip) | Independent overlap counts, correct-delivery endpoints and raw repeat timings. |
| [Stopping, work-cost, and sampling sensitivity](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Sensitivity_Validation.zip) | Mailbox readiness versus strict finish, calibrated relative work, and finite-cohort probability-stratified CRC oracle. |

[Verification notes](VERIFICATION.md) index the same-radius replay, cutoff ties, paired wrong accepts, and timing provenance.

## Pinned components and byte-exact reconstruction

- [Pinned main experiments (S1)](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/cb0421c484f64e1d67b01dfc3b444f8626dda763/RIS_Pilot_Gao_Rev28_S1.zip): unchanged decoder, simulation and replay scripts, archived data, commands and timings. Start with `READ_ME_FIRST.txt`.
- [Exact- and near-tie checks](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/ddd24820169dae53a0b8c0e0dc504cbf97f7ddf1/Paired_Deviations_Tie_Checks.zip): cutoff expansion, direct-CRC reference, per-radius counts, near ties and reconstruction script. The synthetic checks can run without S1.

Use [SHA256.txt](SHA256.txt) to check these two pinned components. To rebuild the original complete ZIP, extract the tie-check archive and run `python build_full_bundle.py`, optionally supplying the local S1 archive. Expected SHA-256:

```text
db2c948a7803bf77052fadb3d82e351664a5b516fe9e56d14c4273d63e289fbb
```

The later checks are separate supplements and do not change that archive or its checksum. LoRaIQ is recorded waveform replay through a simulated RIS, not over-the-air RIS hardware validation. Historical commits and tags remain available.

## Rapid-D alignment

[Download the numerical alignment audit](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/694496f16a460e4ad228829d3fe0e7015bb90e2f/Rapid_D_Alignment.zip). SHA-256 4f4022d6b51af22536ddf8309a911a93d22cb7c928fbd2e27b4a4a911438183f

This supplement pins the pilot matrices and spatial factors for seed 27004. The archived Linux record and native Windows run use different realizations. Aligning pilot eigenvector 4 and user-factor columns 7 and 11 reproduces all 6,912 archived Linux eligibility flags and tentative words on Windows. The procedure is retrospective. See the included README for verification.

## Survivor-prefix reuse

[Download the experiment archive](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/694496f16a460e4ad228829d3fe0e7015bb90e2f/Survivor_Prefix_Reuse.zip) (SHA-256 702663298bdc7f03b066eef27788180371c5bbb8a7a17124168b3ce5635ba364).

The two exploratory cohorts use seeds 240200 and 240201. See the archive README for the paired three-deviation traversal and its indexed reference, direct reconstruction, and decoder timing. The linked inputs are distinct from the earlier 3,107-call cohort.

</details>
