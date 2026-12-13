# Spectral retries for RIS uplinks

Replication materials for *CRC-Guided Traceback After Spectral Retries in RIS Uplinks* by W. S. Gao.

[Download Rev26 Supplementary Archive S1](https://raw.githubusercontent.com/gaowenshuai111/ris-quiet-vs-active-pilots/rev26-s1/RIS_Pilot_Gao_Rev26_S1.zip) and verify the ZIP against [SHA256.txt](SHA256.txt). The archive contains the manuscript source, simulations, recorded waveform subset, packet failure masks and scripts for comparing retry order, thresholds, a peak-location selector, matched randomization, parity alignment, residual Wiener weighting, propagation and length controls and a trellis alternative. Table IX tests a syndrome-guided gate against three fixed final metrics, a matched shuffle, a learned selector and a reverse-only control. Table X covers four CRC mask spans. Tables XI and XII compare syndrome-guided traceback to two-path decoding under a batch deadline and test phase mismatch. Start with READ_ME_FIRST.txt.

LoRaIQ uses one recording session. Table VIII adds a separate HackRF dataset fetched by external16.py. Both are waveform replays with simulated spatial propagation and RIS control. Table IX adds two further HackRF files and a LIVE-RIS envelope stress test. These external recordings and flight measurements must be obtained separately as documented in the archive.





