"""Run the independent HDFS protocol with atomic, epoch-boundary recovery."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .ablation import reset_seed, batches, predict, get_checkpoint
from .data import PARTITIONS, digest
from .metrics import evaluate
from .models import ModelConfig, TraceTransformer
from .permutation import shuffle_valid
from .summarize import summarize


def atomic(path, writer):
    """A complete file replaces its predecessor only after successful write."""
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    tmp.replace(path)


def write_json(path, value):
    atomic(path, lambda p: p.write_text(json.dumps(value, indent=2) + "\n"))


def write_checkpoint(path, value):
    atomic(path, lambda p: torch.save(value, p))


def rng_snapshot(loader, device):
    ns = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "loader": loader.generator.get_state()}


def restore_rng(s, loader, device):
    random.setstate(s["python"])
    ns = s["numpy"]
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    torch.set_rng_state(s["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(s["cuda"])
    loader.generator.set_state(s["loader"])


def run(data, out, seeds, device, batch, epochs, max_hours=10.0, epoch_budget=None):
    if len(set(seeds)) != len(seeds) or not seeds or min(batch, epochs) < 1:
        raise ValueError("Invalid seed/batch/epoch parameters")
    out.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((data / "vocab.json").read_text())
    x = {s: np.load(data / f"X_{s}.npy", allow_pickle=False) for s in PARTITIONS}
    y = {s: np.load(data / f"y_{s}.npy", allow_pickle=False) for s in PARTITIONS}
    lengths = {s: np.load(data / f"len_{s}.npy", allow_pickle=False) for s in PARTITIONS}
    config = ModelConfig(len(vocab), x["train"].shape[1])
    protocol = {"implementation": "independent-hdfs-reference; C4 position-free; epoch-resumable",
        "seeds": list(seeds), "batch": batch, "epochs": epochs, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "model": asdict(config), "full_hyperparameter_protocol": list(seeds) == list(range(42,47)) and batch == 512 and epochs == 12,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "python": sys.version, "cuda_version": torch.version.cuda,
        "code_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "input_sha256": {f"{k}_{s}.npy": digest(data / f"{k}_{s}.npy") for s in PARTITIONS for k in ("X","y","len")} | {"vocab.json": digest(data / "vocab.json")}}
    pp = out / "protocol.json"
    if pp.exists():
        prior = json.loads(pp.read_text())
        # A resumed runtime may change GPU model or Python patch version, but never silently
        # change code, data, model settings, library versions, or CPU/GPU device class.
        allowed = {"gpu", "python"}
        if {k:v for k,v in prior.items() if k not in allowed} != {k:v for k,v in protocol.items() if k not in allowed}:
            raise RuntimeError("Protocol mismatch; preserve the run and investigate before continuing.")
    else:
        write_json(pp, protocol)
    invocation = time.monotonic()
    completed = []
    epoch_count = 0
    def status(seed=None, condition=None, epoch=None, state="running"):
        item = {"state":state,"completed_conditions":completed.copy(),
                "completed_count":len(completed),"total_conditions":len(seeds),
                "current_seed":seed,"training_condition":condition,"last_saved_epoch":epoch,
                "epochs_per_training":epochs,"session_elapsed_seconds":round(time.monotonic()-invocation,1),
                "updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        write_json(out/"status.json",item)
        print(json.dumps(item),flush=True)
    def validate_completed(folder, name, results):
        checkpoint = folder/f"{name}.pt"
        expected = ("C4",)
        if not checkpoint.is_file() or not (folder/f"{name}_training.json").is_file():
            return False
        if len(json.loads((folder/f"{name}_training.json").read_text())) != epochs:
            return False
        sha = digest(checkpoint)
        for c in expected:
            if c not in results or results[c]["checkpoint_sha256"] != sha:
                return False
            score_file = folder/f"{c}_scores.npy"
            if not score_file.is_file() or results[c]["scores_sha256"] != digest(score_file):
                return False
        inv=folder/"invariance.json"
        if not inv.is_file(): return False
        audit=json.loads(inv.read_text())
        if not (np.isfinite(audit["max_absolute_score_difference"]) and audit["max_absolute_score_difference"] <= 1e-5 and audit["n"]==len(y["test"])): return False
        return True
    # Recover verified conditions for every seed before announcing status.
    for seed in seeds:
        folder=out/f"seed_{seed}"
        mp=folder/"metrics.json"
        results=json.loads(mp.read_text()) if mp.exists() else {}
        for name in ("C4",):
            marker=folder/f"{name}.COMPLETE"
            if marker.exists():
                if not validate_completed(folder,name,results):
                    raise RuntimeError(f"Corrupt completed result: {seed} {name}")
                completed.append(f"{seed}:C4")
    status()
    counts = np.bincount(y["train"],minlength=2)
    if (counts==0).any(): raise ValueError("Both classes required")
    for seed in seeds:
        folder=out/f"seed_{seed}"; folder.mkdir(exist_ok=True)
        mp=folder/"metrics.json"
        results=json.loads(mp.read_text()) if mp.exists() else {}
        unordered={s:shuffle_valid(x[s],lengths[s],seed,i) for i,s in enumerate(PARTITIONS)}
        for name,inputs in (("C4",x),):
            marker=folder/f"{name}.COMPLETE"
            if marker.exists(): continue
            reset_seed(seed)
            model=TraceTransformer(config).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
            criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(counts[0]/counts[1],device=device,dtype=torch.float32))
            loader=batches(inputs["train"],y["train"],batch,shuffle=True,seed=seed)
            resume=folder/f"{name}_resume.pt"
            history=[]; best=float("-inf"); best_state=None
            if resume.exists():
                saved=torch.load(resume,map_location="cpu",weights_only=True)
                if saved["seed"]!=seed or saved["condition"]!=name or saved["config"]!=asdict(config):
                    raise RuntimeError("Checkpoint identity mismatch")
                model.load_state_dict(saved["model_state"])
                optimizer.load_state_dict(saved["optimizer_state"])
                history=saved["history"]; best=saved["best_auc"]; best_state=saved["best"]
                restore_rng(saved["rng"],loader,device)
                print(f"Resuming seed {seed} {name} after epoch {len(history)}",flush=True)
            status(seed,name,len(history))
            for epoch in range(len(history)+1,epochs+1):
                if time.monotonic()-invocation >= max_hours*3600 or (epoch_budget is not None and epoch_count>=epoch_budget):
                    status(seed,name,len(history),"paused_at_epoch_boundary")
                    return False
                start=time.monotonic()
                model.train(); accumulated=0.; n=0
                for tokens,target in loader:
                    tokens=tokens.to(device,dtype=torch.long)
                    target=target.to(device,dtype=torch.float32)
                    optimizer.zero_grad(set_to_none=True)
                    loss=criterion(model(tokens),target); loss.backward(); optimizer.step()
                    accumulated+=loss.item()*len(target); n+=len(target)
                val=float(roc_auc_score(y["val"],predict(model,inputs["val"],y["val"],device,batch)))
                history.append({"epoch":epoch,"train_loss":accumulated/n,"validation_roc_auc":val,
                                "elapsed_seconds":round(time.monotonic()-start,2)})
                if val>best:
                    best=val
                    best_state={"model_state":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                                "config":asdict(config),"seed":seed,"epoch":epoch,"validation_roc_auc":val}
                write_checkpoint(resume,{"seed":seed,"condition":name,"config":asdict(config),"model_state":model.state_dict(),
                    "optimizer_state":optimizer.state_dict(),"history":history,"best_auc":best,"best":best_state,"rng":rng_snapshot(loader,device)})
                write_json(folder/f"{name}_training.json",history)
                epoch_count+=1
                print(f"Epoch {seed}/{name} {epoch}/{epochs}: validation ROC AUC {val:.6f}; {history[-1]['elapsed_seconds']} s",flush=True)
                status(seed,name,epoch)
            # All epochs finished, but may have disconnected before best-checkpoint evaluation.
            if best_state is None or len(history)!=epochs: raise RuntimeError("Training history incomplete")
            checkpoint=folder/f"{name}.pt"
            write_checkpoint(checkpoint,best_state)
            write_json(folder/f"{name}_training.json",history)
            best_model=get_checkpoint(checkpoint,device)
            for cond, test in (("C4",x["test"]),):
                scores=predict(best_model,test,y["test"],device,batch)
                shuffled=predict(best_model,unordered["test"],y["test"],device,batch)
                delta=float(np.max(np.abs(scores-shuffled)))
                if not np.isfinite(delta) or delta > 1e-5: raise RuntimeError(f"C4 invariance failed: {delta}")
                write_json(folder/"invariance.json", {"max_absolute_score_difference":delta,"tolerance":1e-5,"n":len(scores)})
                sp=folder/f"{cond}_scores.npy"
                def save_scores(p):
                    with p.open("wb") as f: np.save(f,scores,allow_pickle=False)
                atomic(sp,save_scores)
                results[cond]=evaluate(y["test"],scores)|{"checkpoint_sha256":digest(checkpoint),"scores_sha256":digest(sp)}
            write_json(mp,results)
            if not validate_completed(folder,name,results): raise RuntimeError("Result verification failed")
            atomic(marker,lambda p:p.write_text("verified\n"))
            completed.append(f"{seed}:C4")
            status(seed,name,epochs)
            del model,optimizer,best_model
        atomic(folder/"COMPLETE",lambda p:p.write_text("C4 completed\n"))
    atomic(out/"COMPLETE",lambda p:p.write_text("All requested seeds completed\n"))
    rows=[json.loads((out/f"seed_{seed}"/"metrics.json").read_text())["C4"] for seed in seeds]
    write_json(out/"summary.json", {"seeds":list(seeds),"means":{"C4":{k:float(np.mean([r[k] for r in rows])) for k in ("precision","recall","f1","roc_auc","ap")}},"per_seed":rows})
    status(state="complete")
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(42,47)))
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--max-hours",type=float,default=10.0)
    a=p.parse_args()
    if a.device=="cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA unavailable; stop rather than use CPU or paid runtime.")
    run(a.data,a.out,a.seeds,torch.device(a.device),a.batch,a.epochs,a.max_hours)


if __name__=="__main__": main()
