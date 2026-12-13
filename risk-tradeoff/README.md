# Observed delivery and wrong-acceptance prices

This retrospective calculation is conditional on the logged runs; it does not retune the frozen policies, estimate the price of an error, or recommend an operating point. Correct delivery scores +1, erasure 0 (including late returns), and CRC-valid wrong delivery −λ, λ≥0. The score per arrival is (C−λW)/N. Only the three measured arms within each row group compete; no reject-all option or adaptive switching among packets is added. Scores can therefore be negative. Even if rejection with zero score were available, the displayed crossings would describe only comparisons among measured arms.

Run Python 3.9+ and NumPy with assertions enabled: python price.py /path/to/folder-containing-both-zips
The script checks these exact unmodified source archives by SHA-256 before parsing the raw logs:

* Paired_Deviations_AWGN_Deadline_Integrity.zip 456ee06e2eeec5405214a61bc267c119f648894a5d0cfac48ec145d4e88d3f94
* Paired_Deviations_Locked_Policy_Validation.zip 98d21a3f45d9e94fb54b82e9ad50f37167007111f006ff6e1c46d5d4fbab3499

The regenerated portfolio.csv has 24 groups (dataset, condition, run, endpoint, deadline in microseconds) × 3 arms. Read rational strings as fractions, not dates. The inclusive lo, hi interval is where this arm attains the largest score. Adjacent intervals share endpoints (ties); inf means unbounded, none means never maximal. For each competing arm j we intersect the half-lines C_i−C_j ≥ λ(W_i−W_j), using integer totals across equal numbers of sweeps. A separate check evaluates integer-scaled scores directly at zero, every nonnegative pairwise intersection, intervening midpoints, and beyond the last intersection.

AWGN: sum the two source batches of 32,768 packets per SNR (65,536 total). Strict completion and post-copy sensitivity remain separate. The same inputs recur in the other timing process. For example, the 0 dB, 10 µs strict run changes from P16 to P8 at 2939/25, then to L32-tag at 997/7. Its repeat goes straight from P16 to L32-tag at 3083/34. At 1 dB, 10 µs repeat, moving the endpoint from strict to post-copy adds an L32-tag region from 1318 onward.

Held-out: use only validation and validation-repeat; all three actually timed settings (including the shallow control) compete. Restore the common early exits and replace eligible outcomes with each timed post-copy result. C/W/E means are exact totals divided by 15 sweeps on the same 6,912 arrivals, not independent replications. In Rapid at 10 µs the first switch is 55/2, while the repeat favors L32-tag at all nonnegative prices. In Mixed at 15 µs the repeat switches from L32-tag to P16 at 5/14. The switchpoints are sample ratios, not confidence bounds. A few wrong outcomes, or timing variation on the same word, can reverse or eliminate a crossing. No pooling across endpoints, SNRs, cohorts, deadlines or processes; no inference about service risk.

The two source ZIPs above are nested inside the [held-out policy validation release asset](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Heldout_Policy_Validation.zip). Unpack that outer ZIP into the folder passed to price.py.

The separate audit_rank.py takes the [comparative validation release asset](https://github.com/gaowenshuai111/ris-quiet-vs-active-pilots/releases/download/paired-deviations-replication/Paired_Deviations_Comparative_Validation.zip) as its positional argument. Its stdout reproduces rank-counts.csv by joining the frozen truth geometry to the actual 512-event ascending P8 outcomes. Correct/total is 91/95 at later-seed ranks 1–2 and 4/34 at ranks 3–8; these are fixed-fixture conditional counts, not general probabilities.
