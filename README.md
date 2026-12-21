# Beyond Event Counts — independent research implementation

This source-only repository accompanies the manuscript *Beyond Event Counts*. It contains the exact independently implemented Python sources used for the five-seed C1–C3 and C4 GPU runs and the verified standalone CPU analysis. This is a fresh Git history, separate from the original collaborative Georgia Tech coursework. No original coursework source, credentials or raw log data are included. This revision adds the original independently implemented CPU audit and synthetic-study scripts, aggregate verification reports and a new post-hoc diagnostic. The separately retained run artifacts are being prepared for a cleared archival release.

## Data and preprocessing

Use an authorized copy of the parsed HDFS v1 data (see [LogHub](https://github.com/logpai/loghub)). The preprocessing script consumes `Event_traces.csv` (BlockId, Features), `anomaly_label.csv` and `HDFS.log_templates.csv`. It does not rerun Drain on raw logs. With the exact parsed input files and seed 42, the two-step stratified partition reconstructed all eleven archived artifacts exactly without supplying a split manifest. See `results/verification/split_reconstruction.json` for the input digests and array-by-array verification. This guarantee is specific to those inputs and the tested software environment; a different input or software version may produce a different split.

From the repository root, with the dependencies installed:

```bash
(cd hdfs_order_gpu && python -m independent_hdfs.data --raw /absolute/path/to/parsed-data --out /absolute/path/to/sequences --split-manifest /authorized/path/to/splits.json)
(cd hdfs_order_gpu && python -m independent_hdfs.counts --data /absolute/path/to/sequences --out /absolute/path/to/count-results)
```

For the verified seed-42 reconstruction, omit `--split-manifest` and use the same parsed inputs and data ordering; supplying the archived manifest is also supported. The data module also supports `--compare-archive` for verifying reconstructed arrays against an authorized archived copy.

## Reproduce RQ1a and Appendix A

The original independent scripts and the aggregate replay reports from the December 18 replication draft are retained (not reconstructed from the paper). Use Python 3.12.16 and `python -m pip install -r requirements-cpu-replay.txt` for the archived CPU replay; synthetic Transformer replay used PyTorch 2.16.0+cpu as recorded in the verification report. The frozen synthetic generator verifies its full manifest, including the recorded Python version; preserve the recorded environment.

```bash
export PYTHONPATH="$PWD/hdfs_order_gpu"
export DATA=/absolute/path/to/sequences
export RAW=/absolute/path/to/parsed-data
export OUT=/absolute/path/to/new-cpu-results
mkdir -p "$OUT"
python extended_logistic.py --data "$DATA" --out "$OUT/extended_grid.json"
python negative_control.py --data "$DATA" --out "$OUT/negative_control.json"
python followup/hdfs_cpu_baselines.py --data "$DATA" --out "$OUT/lookup_groupfold.json"
python followup/hdfs_representation_audit.py --data "$DATA" --raw "$RAW" --out "$OUT/representation_audit.json"
python followup/agent_sandbox.py --out "$OUT/synthetic_data"
python followup/agent_sandbox_count_baseline.py --data "$OUT/synthetic_data" --out "$OUT/synthetic_counts.json"
python followup/agent_sandbox_transformer.py --data "$OUT/synthetic_data" --out "$OUT/synthetic_models" --report "$OUT/synthetic_transformer.json"
python -m unittest discover -s tests -v
```

The audit includes full untruncated traces, exact representation ambiguities and recurrence; the count baseline includes the training-only lookup and five count-group-disjoint folds. The frozen synthetic generator/count reports are in `results/verification/` as required by the synthetic Transformer runner. The synthetic experiment is an illustration, not real telemetry. Historical software fixtures are not paper results; the earlier C4 fixture is preserved in provenance and targets a different earlier C4 snapshot.

## Reproduce training

Use an authorized, matching processed dataset directory containing the vocabulary and all train/validation/test token, label and length arrays. Use separate output directories (the original runners validate protocol and input checksums and resume atomically). In the run directories below, the two snapshots intentionally share the module name but must be invoked separately. The C4 version does not implement C1–C3 training.

From the repository root, install the reference implementation requirements (`python -m pip install -r requirements-gpu.txt`) in a suitable Python environment with CUDA-enabled PyTorch. Both completed runs recorded Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6, Python 3.13.18. These versions are taken from the saved run protocols; the generic GPU requirements support inspection/portable execution but are not a bitwise-reproduction guarantee. GPU computations were not forced into deterministic-algorithms mode. Set absolute paths for DATA and RESULTS.

```bash
export DATA=/absolute/path/to/sequences
export RESULTS=/absolute/path/to/results
(cd hdfs_order_gpu && python -m independent_hdfs.colab_resumable --data "$DATA" --out "$RESULTS/hdfs_order_gpu" --device cuda --seeds 42 43 44 45 46 --epochs 12 --batch 512)
(cd hdfs_order_c4_gpu && python -m independent_hdfs.colab_resumable --data "$DATA" --out "$RESULTS/hdfs_order_c4_gpu" --device cuda --seeds 42 43 44 45 46 --epochs 12 --batch 512)
```

C2 is inference using the C1 checkpoint with permuted input. C3 is independently trained with permuted input. C4 removes learned positional embeddings and checks the full test set under deterministic valid-token permutations with tolerance 1e-5. The two GPU snapshots retain their original scripts, including legacy non-resumable helpers; use the resumable commands above for the final protocol.

## Reproduce final CPU analysis

```bash
python -m pip install -r requirements-cpu.txt
python analyze.py --data "$DATA" --results "$RESULTS" --out "$RESULTS/final_cpu_analysis"
```

The analysis checks all 20 scores and checkpoint hashes against their recorded metadata, verifies data hashes, recomputes classification metrics, paired seed contrasts and two one-sided-test equivalence decisions via 90% t intervals, stratifies recurrence and errors, and calculates whole-group and class-stratified count-group bootstrap intervals (2000 draws; seed 20261218). It requires the original per-seed result files, including checkpoints and score arrays, which remain private. The legacy notebook cell is retained only for provenance and is not a standalone program. Source hashes are recorded in SOURCE_SHA256.json. The original analysis script is preserved verbatim as `provenance/analyze_original.py`; the current script tightens the exact-sequence recurrence assertion to 56,302 seen and 1,205 unseen, matching both the stored neural analysis and independent representation audit. No metric formula or decision rule changed.

The standalone CPU analysis was replayed from the private replication addendum and reproduced the full analysis JSON exactly after archive manifest verification. This source-only repository is designed for implementation review; it is not a complete artifact archive, and exact replay of the published numerical results requires the matching data and saved run artifacts.

## Post hoc threshold-robustness diagnostic

```bash
python matched_recall.py --data "$DATA" --results "$RESULTS" --out "$RESULTS/matched_recall_posthoc.json"
python -m pip install -r requirements-plot.txt
python plot_seed_metrics.py --analysis results/verification/analysis.json --out "$RESULTS/seed_metrics.pdf"
```

The additional analysis uses verified saved test-score rankings and includes ties at the lowest positive-score cutoff needed to attain target recall 99%, 99.5%, or 99.9%. More precisely, it chooses the **highest threshold attaining at least the target** and includes every equal score. This is a descriptive, test-label-dependent ranking diagnostic, not a deployable operating point or validation-selected threshold, and does not change the primary F1 analysis. At 99.5% target recall, C1 and C4 average 11 and 10 false positives respectively; realized recall is reported because score ties can produce overshoot. Full per-seed aggregate results are supplied.

## Verified aggregate outcomes

| Condition | Mean F1 |
|---|---:|
| C1 | 0.9854708684 |
| C2 | 0.9848350852 |
| C3 | 0.9843235549 |
| C4 | 0.9855932108 |

Primary C1 minus C4: mean F1 difference -0.0001223424; 90% paired seed t interval [-0.0054706443, 0.0052259595]; 95% interval [-0.0070877898, 0.0068431050]. Equivalence at the primary +/-0.005 margin is **not established**; at +/-0.01 it is established in sensitivity analysis. Maximum observed C4 permutation score difference: 1.7881393432617188e-7. These outcomes are specific to the retained split and protocol, not evidence of general equivalence across datasets or architectures.

## Attribution and provenance

The earlier Georgia Tech collaborative coursework is credited to Umar Rafi, Daniel Bird, Sean McGee and Ahmed Khamis. This separately implemented reference pipeline was written for the research methodology with ChatGPT assistance; it does not import or redistribute the original coursework implementation. Prior code was inspected in earlier research work, so this is not a legally certified clean-room implementation. The independent source code and associated documentation are provided under the MIT License. This license does not purport to license the upstream HDFS dataset, original collaborative coursework, or separately distributed data and model artifacts.
