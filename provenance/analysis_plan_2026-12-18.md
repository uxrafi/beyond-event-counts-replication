# EMSE analysis plan amendment — 2026-12-18 (Pacific time)

Status: dated amendment during the independent reimplementation rerun. Historical collaborative scores and some partial independent progress were previously known. This is not a prospective preregistration of the original experiment. No completed independent C1–C4 result set has been inspected to choose this amendment's rules.

## Fixed primary equivalence decision

- Preserve exactly the existing C1–C3 protocol: seeds 42–46, 12 epochs, existing model, checkpoints, split, fixed permutations, threshold 0.5 and score arrays. C4 is the separately implemented position-free control, trained under matching settings.
- The primary equivalence comparison is C1 − C3 in anomaly-class F1. The primary symmetric margin is an absolute 0.005 (half a percentage point). This benchmark-scale tolerance is a transparent analytical convention rather than an externally validated operational cost threshold.
- Use paired seed differences. Perform two one-sided t tests at alpha 0.05; equivalence requires the 90% paired t interval to lie strictly within [−0.005, +0.005]. A 95% interval estimates the directional difference; failure to establish equivalence is not evidence of a difference.
- AP is the complementary threshold-free metric; C1 − C4 and C1 − C2 are complementary comparisons. Report 0.0025 and 0.01 F1 margins as sensitivity analyses; analogous AP margins are descriptive rather than claims of operational equivalence. No change to margins based on the completed independent results.
- Report per-seed F1/AP, paired contrasts, stratified results and nominal McNemar discordance. Use a count-group cluster bootstrap with 2,000 draws and fixed RNG seed 20261218, sampling the observed distinct test count groups with replacement and retaining all group members and paired condition scores. In each draw, apply shared multiplicities across all seeds and conditions; discard and count draws missing either class. Report percentile 95% intervals for per-seed and fixed-seed-mean F1/AP contrasts. These intervals are conditional on the observed group structure, fixed split and trained models, not cross-system uncertainty.
- The full analysis runs only after all C1–C4 completion markers, linked checkpoints, score digests, source and input provenance are verified. No partial outcomes enter the manuscript.
- All deviations will be documented. No historical team results will be substituted for independent outcomes.

