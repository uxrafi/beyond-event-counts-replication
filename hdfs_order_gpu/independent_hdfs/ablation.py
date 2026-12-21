"""Fresh C1/C2/C3 runner: independent C1/C3 training, C2 reuses C1 checkpoint."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

from .data import PARTITIONS, digest
from .metrics import evaluate
from .models import ModelConfig, TraceTransformer
from .permutation import shuffle_valid


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batches(x, y, batch, shuffle=False, seed=0):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, generator=g, num_workers=0)


@torch.inference_mode()
def predict(model, x, y, device, batch):
    model.eval()
    values = []
    for tokens, _ in batches(x, y, batch):
        values.append(torch.sigmoid(model(tokens.to(device, dtype=torch.long))).cpu().numpy())
    return np.concatenate(values)


def train(x, y, config, seed, device, batch, epochs, path):
    reset_seed(seed)
    model = TraceTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    counts = np.bincount(y["train"], minlength=2)
    if (counts == 0).any():
        raise ValueError("Both train classes are required")
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(counts[0] / counts[1], device=device, dtype=torch.float32))
    loader = batches(x["train"], y["train"], batch, shuffle=True, seed=seed)
    best, rows = float("-inf"), []
    for epoch in range(1, epochs + 1):
        model.train()
        accumulated, n = 0., 0
        for tokens, target in loader:
            tokens, target = tokens.to(device, dtype=torch.long), target.to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tokens), target)
            loss.backward()
            optimizer.step()
            accumulated += loss.item() * len(target)
            n += len(target)
        val_score = float(roc_auc_score(y["val"], predict(model, x["val"], y["val"], device, batch)))
        rows.append({"epoch": epoch, "train_loss": accumulated / n, "validation_roc_auc": val_score})
        # Earliest checkpoint wins ties; only validation determines selection.
        if val_score > best:
            best = val_score
            torch.save({"model_state": model.state_dict(), "config": asdict(config),
                        "seed": seed, "epoch": epoch, "validation_roc_auc": best}, path)
    return rows


def get_checkpoint(path, device):
    item = torch.load(path, map_location=device, weights_only=True)
    model = TraceTransformer(ModelConfig(**item["config"])).to(device)
    model.load_state_dict(item["model_state"])
    return model


def run(data, out, seeds, device, batch, epochs):
    if len(set(seeds)) != len(seeds) or not seeds or batch < 1 or epochs < 1:
        raise ValueError("Require distinct nonempty seed list and positive batch/epochs")
    out.mkdir(parents=True, exist_ok=False)
    vocabulary = json.loads((data / "vocab.json").read_text())
    x = {s: np.load(data / f"X_{s}.npy", allow_pickle=False) for s in PARTITIONS}
    y = {s: np.load(data / f"y_{s}.npy", allow_pickle=False) for s in PARTITIONS}
    length = {s: np.load(data / f"len_{s}.npy", allow_pickle=False) for s in PARTITIONS}
    config = ModelConfig(len(vocabulary), x["train"].shape[1])
    full_protocol = tuple(seeds) == tuple(range(42, 47)) and batch == 512 and epochs == 12
    protocol = {"status": "new implementation; historical checkpoints incompatible",
        "seeds": list(seeds), "batch": batch, "epochs": epochs, "device": str(device),
        "model": asdict(config), "full_hyperparameter_protocol": full_protocol,
        "torch_version": torch.__version__, "numpy_version": np.__version__, "python": sys.version,
        "input_sha256": {f"{prefix}_{s}.npy": digest(data / f"{prefix}_{s}.npy")
                         for s in PARTITIONS for prefix in ("X", "y", "len")}}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    for seed in seeds:
        folder = out / f"seed_{seed}"
        folder.mkdir()
        unordered = {s: shuffle_valid(x[s], length[s], seed, i) for i, s in enumerate(PARTITIONS)}
        results = {}
        for name, inputs in (("C1", x), ("C3", unordered)):
            checkpoint = folder / f"{name}.pt"
            history = train(inputs, y, config, seed, device, batch, epochs, checkpoint)
            model = get_checkpoint(checkpoint, device)
            for condition, test in ((("C1", x["test"]), ("C2", unordered["test"]))
                                    if name == "C1" else (("C3", unordered["test"]),)):
                values = predict(model, test, y["test"], device, batch)
                np.save(folder / f"{condition}_scores.npy", values)
                results[condition] = evaluate(y["test"], values) | {"checkpoint_sha256": digest(checkpoint)}
            (folder / f"{name}_training.json").write_text(json.dumps(history, indent=2) + "\n")
        if results["C1"]["checkpoint_sha256"] != results["C2"]["checkpoint_sha256"]:
            raise RuntimeError("C2 did not reuse C1 checkpoint")
        (folder / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        (folder / "COMPLETE").write_text("C1, C2, C3 completed\n")
    (out / "COMPLETE").write_text("All requested seed pairs completed\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 47)))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    a = p.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    run(a.data, a.out, a.seeds, device, a.batch, a.epochs)


if __name__ == "__main__":
    main()
