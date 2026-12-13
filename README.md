# CRC-Guided Paired Deviations: Rev32 replication

| Archive | Contents |
| --- | --- |
| [Main experiments: Rev28 S1](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/cb0421c484f64e1d67b01dfc3b444f8626dda763/RIS_Pilot_Gao_Rev28_S1.zip) | Unchanged archive used by Rev32 for the principal experiments. It contains the decoder, run instructions, simulation and replay scripts, archived results and timing records. Start with `READ_ME_FIRST.txt`. |
| [Rev32 cutoff-expansion supplement](RIS_Pilot_Gao_Rev32_Cutoff_Check.zip) | Compiled-test sources, all-seed and fixed-seed references, per-radius node counts, raw timing, environment and run instructions. It can run the synthetic cutoff checks without S1. |

## Rebuild the combined Rev32 ZIP

The compact supplement avoids uploading a second copy of the main archive. Extract it and run `python build_full_bundle.py` to download the pinned S1 and recreate the **byte-for-byte** combined ZIP cited in the Rev32 paper. If the local S1 ZIP is already present, pass its path to the script instead.

Combined ZIP SHA-256: `557dcd861d83a2e22b24d4e203bd4c19ef5707145eee098bb0be0e4cd5223510`.

Check the two GitHub downloads against [SHA256.txt](SHA256.txt). Earlier snapshots remain in Git history. These results are software experiments, not a synchronized RIS hardware test.
