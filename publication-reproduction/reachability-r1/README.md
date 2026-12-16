# CRC Reachability Bounds: reproduction R1

**Manuscript 47 / Technical Supplement 35.** This release of the replication data covers main Table III and supplementary Tables S34–S35. The paper PDFs are not part of the public archive.

- [Download CRC_Reachability_Replication_R1.zip](./CRC_Reachability_Replication_R1.zip)
- [Download SHA256SUMS.txt](./SHA256SUMS.txt)

Archive SHA-256: `73606f9d5a383e74a1d9e413cf2e2977a363896d051a63214386afda7db1513c`. The ZIP has an internal manifest as well. Use the revision of this page linked in the manuscript if you want an immutable copy.

## Recount the reported results

Extract the ZIP, open its directory and use the documented Windows x64 environment (Python 3.9 / NumPy 2.0.2 for the reference runs). The recount itself also ran on Linux.

```powershell
python recount.py
python verify.py
```

| Table | Recorded inputs | Check |
| --- | --- | --- |
| III | Series 41–43 (rank 32, 2,048 words per code family) | medians per arm and paired batch-time savings |
| S34 | Series 21–23 and 31–33 | exploratory radius and index-size comparisons |
| S35 | Series 41–43 | all decisions, wrong accepts, erasures, fallbacks and individual timing runs |

The independent metric check uses the 6,144 series-41 inputs. It recomputes path costs but does not prove that every excluded path was infeasible. Timing repeats use the same inputs on one host and exclude the radio front end. See the ZIP's README for a fresh build and timing commands.

## Historical experiments

[Historical reproduction index pinned before R1](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/blob/82fa167d42f2a69885376b466990bae551e15470/publication-reproduction/README.md). Earlier sensitivity and prefix-reuse evidence is outside the new ZIP.
