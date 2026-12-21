import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from independent_hdfs.data import build, compare_arrays, make_partitions, parse_trace, read_vocabulary
from independent_hdfs.counts import retained_counts, fit_counts
from independent_hdfs.metrics import evaluate
from independent_hdfs.permutation import shuffle_valid


def write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


class DataTests(unittest.TestCase):
    def test_dataset_from_csvs_uses_labels_not_trace_status(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write_csv(p / "HDFS.log_templates.csv", ["EventId", "EventTemplate"], [("E10", "b"), ("E2", "a")])
            write_csv(p / "anomaly_label.csv", ["BlockId", "Label"], [(f"blk_{i}", "Anomaly" if i % 2 else "Normal") for i in range(6)])
            write_csv(p / "Event_traces.csv", ["BlockId", "Label", "Features"],
                      [(f"blk_{i}", "Success", "[E2,E10,E2,E2]" if i % 2 else "[E10,E2]") for i in range(6)])
            manifest = p / "manifest.json"
            manifest.write_text(json.dumps({"train":["blk_0","blk_1"],"val":["blk_2","blk_3"],"test":["blk_4","blk_5"]}))
            out = p / "out"
            summary = build(p, out, 3, split_manifest=manifest)
            self.assertEqual(summary["n_truncated"], 3)
            np.testing.assert_array_equal(np.load(out / "y_test.npy"), [0, 1])
            np.testing.assert_array_equal(np.load(out / "X_test.npy"), [[3, 2, 0], [2, 3, 2]])
            np.testing.assert_array_equal(np.load(out / "full_counts_test.npy"), [[1, 1], [3, 1]])
            self.assertTrue(all(compare_arrays(out, out).values()))
            self.assertEqual(read_vocabulary(p / "HDFS.log_templates.csv")["E2"], 2)
            self.assertEqual(parse_trace("[E999]", {"<UNK>":1}), [1])

    def test_bad_manifest(self):
        with self.assertRaises(ValueError):
            make_partitions(["a","b","c"], np.array([0,1,0]), 42, {"train":["a"],"val":["a"],"test":["c"]})

    def test_stratification(self):
        ids = [str(i) for i in range(100)]
        y = np.tile([0, 1], 50)
        parts = make_partitions(ids, y, 42)
        self.assertEqual([len(v) for v in parts.values()], [80, 10, 10])
        self.assertEqual([int(y[v].sum()) for v in parts.values()], [40, 5, 5])


class ExperimentTests(unittest.TestCase):
    def test_shuffle_preserves_counts_padding_and_seed(self):
        x = np.array([[2,3,2,4,0,0],[3,4,5,2,3,0],[5,0,0,0,0,0]], dtype=np.int32)
        lengths = np.array([4,5,1])
        y = shuffle_valid(x,lengths,42,0)
        np.testing.assert_array_equal(y,shuffle_valid(x,lengths,42,0))
        np.testing.assert_array_equal(x == 0, y == 0)
        np.testing.assert_array_equal(retained_counts(x,6),retained_counts(y,6))
        with self.assertRaises(ValueError): shuffle_valid(x,np.array([2,5,1]),42,0)

    def test_logistic_selection_and_scores(self):
        x = np.array([[2,0],[2,0],[1,0],[0,1],[0,2],[0,2]])
        y = np.array([0,0,0,1,1,1],dtype=np.int8)
        model, selected, grid = fit_counts(x,y,x,y)
        result = evaluate(y,model.predict_proba(x)[:,1])
        self.assertEqual(len(grid),5)
        self.assertEqual(selected["C"],.01)
        self.assertEqual(result["roc_auc"],1.)

    def test_metrics_exact_ties_threshold(self):
        m = evaluate([0,1],[.5,.5])
        self.assertEqual((m["tp"],m["fp"],m["tn"],m["fn"]),(1,1,0,0))
        self.assertEqual(m["ap"],.5)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class NeuralTests(unittest.TestCase):
    def test_transformer_token_mask_logits(self):
        import torch
        from independent_hdfs.models import ModelConfig, TraceTransformer
        model=TraceTransformer(ModelConfig(10, embedding=16, heads=4, width=32)).eval()
        with torch.inference_mode():
            a=model(torch.tensor([[2,3,4,0]]))
            b=model(torch.tensor([[2,3,4,0,0,0]]))
        self.assertEqual(tuple(a.shape),(1,))
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        with self.assertRaises(ValueError): model(torch.zeros((1,4),dtype=torch.long))

    def test_small_ablation_uses_same_checkpoint(self):
        import torch
        from independent_hdfs.ablation import run
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"vocab.json").write_text(json.dumps({"<PAD>":0,"<UNK>":1,"E1":2,"E2":3}))
            for s in ("train","val","test"):
                np.save(p/f"X_{s}.npy",np.array([[2,3,0],[3,2,0],[2,2,0],[3,3,0]],dtype=np.int32))
                np.save(p/f"y_{s}.npy",np.array([0,1,0,1],dtype=np.int8))
                np.save(p/f"len_{s}.npy",np.array([2,2,2,2],dtype=np.int32))
            out=p/"out"
            run(p,out,[42],torch.device("cpu"),2,1)
            m=json.loads((out/"seed_42"/"metrics.json").read_text())
            self.assertEqual(m["C1"]["checkpoint_sha256"],m["C2"]["checkpoint_sha256"])
            self.assertTrue((out/"COMPLETE").exists())
            from independent_hdfs.summarize import summarize
            report = summarize(out)
            self.assertFalse(report["full_hyperparameter_protocol"])
            self.assertIsNone(report["comparisons"]["C1_minus_C3"]["f1"]["paired_95pct_t_interval"])
            (out/"COMPLETE").unlink()
            with self.assertRaises(ValueError): summarize(out)


if __name__ == "__main__":
    unittest.main()
