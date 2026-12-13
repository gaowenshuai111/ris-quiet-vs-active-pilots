# CRC-Guided Paired Deviations: Rev30 replication

Two archives serve different parts of the manuscript.

| Archive | Contents |
| --- | --- |
| [Main experiments: Rev28 S1](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/cb0421c484f64e1d67b01dfc3b444f8626dda763/RIS_Pilot_Gao_Rev28_S1.zip) | Fixed archive used by Rev30 for its principal experiments. Contains the decoder, run instructions, simulation and replay scripts, archived results and timing records. Start with `READ_ME_FIRST.txt`. The filename deliberately retains Rev28 because the archived bytes have not changed. |
| [Rev30 cutoff-tie check](RIS_Pilot_Gao_Rev30_Tie_Check.zip) | Standalone check against the archived C decoder using 257 inputs and four radius indices, expected results, and run instructions. Start with `README.txt`. This supplement does not replace the main archive. |

Check both downloads against [SHA256.txt](SHA256.txt). The main archive is pinned to [commit `cb0421c484f6`](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/commit/cb0421c484f64e1d67b01dfc3b444f8626dda763). Older snapshots remain under their [original Git tags](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/tags); they are no longer duplicated on the default branch.

These materials describe simulations and software tests, not a synchronized RIS hardware experiment.
