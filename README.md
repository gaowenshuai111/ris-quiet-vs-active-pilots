# Paired Deviations: replication materials

| Download | Contents |
| --- | --- |
| [Pinned main experiments (S1)](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/cb0421c484f64e1d67b01dfc3b444f8626dda763/RIS_Pilot_Gao_Rev28_S1.zip) | Unchanged main archive: decoder, simulation and replay scripts, archived results, commands and timing records. Start with `READ_ME_FIRST.txt`. |
| [Exact- and near-tie checks](Paired_Deviations_Tie_Checks.zip) | Cutoff-expansion implementation, direct-CRC verification, per-radius node counts, near-tie sensitivity, raw timings and environment. The synthetic checks do not need S1. |

## Full submission package
Extract the tie-check ZIP and run `python build_full_bundle.py`. It retrieves the pinned S1 (or accepts the local S1 path) and recreates `Paired_Deviations_Replication.zip` byte for byte, without keeping a second copy of S1 on the default branch.

Full ZIP SHA-256: `db2c948a7803bf77052fadb3d82e351664a5b516fe9e56d14c4273d63e289fbb`.

Use [SHA256.txt](SHA256.txt) to check the two repository downloads. Historical snapshots remain retrievable by their fixed commits and tags. These are simulations and software checks, not physical RIS validation.
