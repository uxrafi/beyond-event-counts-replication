# Beyond Event Counts — independent research implementation

This source-only repository accompanies the manuscript *Beyond Event Counts*. It contains the exact independently implemented Python sources used for the five-seed C1–C3 and C4 GPU runs and the verified standalone CPU analysis. This is a fresh Git history, separate from the original collaborative Georgia Tech coursework. No original coursework source, raw data, processed sequence arrays, individual scores, checkpoints, credentials, or archived split manifest are included.

## Data and preprocessing

Use an authorized copy of the parsed HDFS v1 data (see [LogHub](https://github.com/logpai/loghub)). The preprocessing script consumes `Event_traces.csv` (BlockId, Features), `anomaly_label.csv` and `HDFS.log_templates.csv`. It does not rerun Drain on raw logs. The archived order-preserving split manifest and processed arrays are not distributed here. A new stratified split is a separate experiment, not an exact reproduction of reported values.

From the repository root, with the dependencies installed:

```bash
(cd hdfs_order_gpu && python -m independent_hdfs.data --raw /absolute/path/to/parsed-data --out /absolute/path/to/sequences --split-manifest /authorized/path/to/splits.json)
(cd hdfs_order_gpu && python -m independent_hdfs.counts --data /absolute/path/to/sequences --out /absolute/path/to/count-results)
```

Omit `--split-manifest` only for a new split. The data module also supports `--compare-archive` for verifying reconstructed arrays against an authorized archived copy.

## Reproduce training

Use an authorized, matching processed dataset directory containing the vocabulary and all train/validation/test token, label and length arrays. Use separate output directories (the original runners validate protocol and input checksums and resume atomically). In the run directories below, the two snapshots intentionally share the module name but must be invoked separately. The C4 version does not implement C1–C3 training.

From the repository root, install the reference implementation requirements (`python -m pip install -r requirements-gpu.txt`) in a suitable Python environment with CUDA-enabled PyTorch. In Colab the completed runs used a Tesla T4. Set absolute paths for DATA and RESULTS.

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

The analysis checks all 20 scores and checkpoint hashes against their recorded metadata, verifies data hashes, recomputes classification metrics, paired seed contrasts and two one-sided-test equivalence decisions via 90% t intervals, stratifies recurrence and errors, and calculates whole-group and class-stratified count-group bootstrap intervals (2000 draws; seed 20261218). It requires the original per-seed result files, including checkpoints and score arrays, which remain private. The legacy notebook cell is retained only for provenance and is not a standalone program. Source hashes are recorded in SOURCE_SHA256.json.

The standalone CPU analysis was replayed from the private replication addendum and reproduced the full analysis JSON exactly after archive manifest verification. This source-only repository is designed for implementation review; it is not a complete artifact archive, and exact replay of the published numerical results requires the matching data and saved run artifacts.

## Verified aggregate outcomes

| Condition | Mean F1 |
|---|---:|
| C1 | 0.9854708684 |
| C2 | 0.9848350852 |
| C3 | 0.9843235549 |
| C4 | 0.9855932108 |

Primary C1 minus C4: mean F1 difference -0.0001223424; 90% paired seed t interval [-0.0054706443, 0.0052259595]; 95% interval [-0.0070877898, 0.0068431050]. Equivalence at the primary +/-0.005 margin is **not established**; at +/-0.01 it is established in sensitivity analysis. Maximum observed C4 permutation score difference: 1.7881393432617188e-7. These outcomes are specific to the retained split and protocol, not evidence of general equivalence across datasets or architectures.

## Attribution and provenance

The earlier Georgia Tech collaborative coursework is credited to Umar Rafi, Daniel Bird, Sean McGee and Ahmed Khamis. This separately implemented reference pipeline was written for the research methodology with ChatGPT assistance; it does not import or redistribute the original coursework implementation. Prior code was inspected in earlier research work, so this is not a legally certified clean-room implementation. The public source is provided for research inspection; no separate open-source license has been selected.
