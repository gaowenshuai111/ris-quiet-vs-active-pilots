# Paired Deviations: replication materials

Start with the [replication release](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/tag/paired-deviations-replication). The main archive and published supplements each have a SHA-256 reported under Release Assets. The main four-state results and later decoder-only controls are separate.

The [verification notes](VERIFICATION.md) cover the latest cutoff-tie replay, paired wrong-accept tests, and timing provenance, with links to the existing reproducible data.

| Download | Contents |
| --- | --- |
| [Same-radius and deadline checks](radius-deadline/Paired_Deviations_Radius_and_Deadline_Validation.zip) | Matched $B_8$ ordered-search comparison: source, exhaustive oracle, per-packet paths and wall-clock sweeps; retrospective trajectory intervals on existing deadline traces. SHA-256: `15a48d4c545f33fdc4114772372362e5edabe5ffb0c00be2c3b0bbe22c6fbc62` |
| [Wrong-delivery cost and covered-rank audit](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/tree/c256598a08c28693701cb3f4f2b60b1f94033465/risk-tradeoff) | Exact choices as the assumed cost of wrong delivery changes; checks from already archived raw AWGN, held-out and geometry data. |
| [Held-out policy validation](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Heldout_Policy_Validation.zip) | Pre-test locked policy, independent seeded link cohorts, joint C/W/E and timing tails, fixed-radius seed comparison, and verified geometry counts. SHA-256: `afe0203edee7b0df6b35d17bb9efdb567f4f11e9b2dfa0dd7b90ee96737bc40f` |
| [Comparative validation](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Comparative_Validation.zip) | Measured policy frontier and timing repeats, same-pool seed-order and true-path diagnostics, W/AR and direct-channel controls, same-input precision, and matched-correct-delivery integrity. Includes protocols, code, raw results and checks. SHA-256: `bde72748585ba29ecf0bacdc683ad64bc5d1478680995cc80edfdcbc256ce983` |
| [Original complete replication ZIP](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Replication.zip) | Pinned main experiments and cutoff/near-tie checks. This archive is unchanged. |
| [Decoder checks and frozen inputs](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Decoder_Checks.zip) | Same-candidate CRC ablation, cooperative deadlines, and cutoff audit. Includes the Rapid-C and Rapid-D Linux fixtures used by later tests. |
| [Windows replication and frozen inputs](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Windows_Replication_Results.zip) | Native Rapid-D rerun, Windows/Linux fixed-input equivalence, and the regenerated Windows fixture used by later tests. |
| [Timing and October LoRaIQ replay](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Followup_Experiments.zip) | Native Windows timing repeat and Windows/Linux replay records. The Windows replay matches the archive; timing is run-dependent. |
| [AWGN risk and quantization](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Reliability_Quantization.zip) | Paired CRC wrong-accept counts and fixed-seed versus cutoff-expansion tests at 3, 4, 6 and 8 bits. |
| [Eight-state encoder transfer](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Eight_State_Validation.zip) | Direct-AWGN results and independent references for the octal (13,15) convolutional encoder; not the eight-state predictor. |
| [Stronger L32 baseline](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Stronger_List_Baseline.zip) | Changed-prefix reuse and CRC-tag controls; exact candidate-order comparison and matched decoder timing. |
| [Equal-deadline comparison](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Equal_Deadline.zip) | Matched polling and prefix-reuse L32 under enforced deadlines (Sec. V-D). |
| [AR retry metric comparison](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_AR_Metric_Comparison.zip) | Matched W/AR search and decoder-only timings (Sec. V-F). |
| [Delivery and deep-search diagnostics](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Delivery_and_Search_Diagnostics.zip) | All-arrival outcomes, matched six-arm timing and depth-limited attribution (Secs. V-A and V-H). |
| [Interpretation audit and repeat sweeps](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Interpretation_Audit.zip) | Independent overlap counts, correct-delivery endpoints and raw repeat timings (Secs. V-A and V-H). |
| [Fresh-seed fixed-work control](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Fresh_Seed_Budget.zip) | Locked new seeds, shared CRC-tagged trellis, event-capped P8/P16 and L16/L32, and independent timing. |
| [Mechanism and tagged deadline validation](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Mechanism_and_Deadline_Validation.zip) | Exact CRC product-trellis reference, changed-prefix syndrome checks and repeated tagged-list wall-clock limits. |
| [Stopping, work-cost, and sampling sensitivity](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Sensitivity_Validation.zip) | Mailbox readiness versus strict finish, calibrated relative work, and finite-cohort probability-stratified CRC oracle. |

## Pinned components and byte-exact reconstruction

- [Pinned main experiments (S1)](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/cb0421c484f64e1d67b01dfc3b444f8626dda763/RIS_Pilot_Gao_Rev28_S1.zip): unchanged decoder, simulation and replay scripts, archived data, commands and timings. Start with `READ_ME_FIRST.txt`.
- [Exact- and near-tie checks](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/ddd24820169dae53a0b8c0e0dc504cbf97f7ddf1/Paired_Deviations_Tie_Checks.zip): cutoff expansion, direct-CRC reference, per-radius counts, near ties and reconstruction script. The synthetic checks can run without S1.

Use [SHA256.txt](SHA256.txt) to check these two pinned components. To rebuild the original complete ZIP, extract the tie-check archive and run `python build_full_bundle.py`, optionally supplying the local S1 archive. Expected SHA-256:

```text
db2c948a7803bf77052fadb3d82e351664a5b516fe9e56d14c4273d63e289fbb
```

The later checks are separate supplements and do not change that archive or its checksum. LoRaIQ is recorded waveform replay through a simulated RIS, not over-the-air RIS hardware validation. Historical commits and tags remain available.
