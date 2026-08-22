# Cross-sectional Alpha V1 Sanity Check Report

Decision: `PASS_ALL_SANITY_CHECKS`

- Label recomputation: `PASS_LABEL_RECOMPUTATION`, absolute 100/100 and relative 100/100 float32 bit-exact.
- Fixed-512 memorization: `PASS_SMALL_SAMPLE_OVERFIT`, Huber 0.761267 → 1.64052e-05.
- Shuffled-label: `PASS_NO_REPEATABLE_LEAKAGE_PATTERN`; positive/negative individual exclusions=3/3, cross-seed 95% interval=[-0.007258725151752751, 0.009113415174662286].

No data at or after 2026-04-01 were read. Sanity checkpoints are never promoted.
