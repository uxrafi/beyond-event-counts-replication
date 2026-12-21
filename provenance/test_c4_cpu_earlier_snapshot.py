"""Tiny CPU smoke/resume tests; not HDFS results."""
from pathlib import Path
import tempfile,json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent/"c4_source"))
from independent_hdfs.models import TraceTransformer,ModelConfig
from independent_hdfs.colab_resumable import run
torch.set_num_threads(1)
torch.manual_seed(17)
model=TraceTransformer(ModelConfig(5,max_len=4,embedding=16,heads=4,width=32)).eval()
x=torch.tensor([[1,2,2,0],[3,1,0,0]])
z=torch.tensor([[2,1,2,0],[1,3,0,0]])
with torch.no_grad():
    assert torch.allclose(model(x),model(z),atol=1e-6,rtol=1e-5)
assert not model.positions.weight.requires_grad
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); data=root/"data"; data.mkdir()
    (data/"vocab.json").write_text(json.dumps({"PAD":0,"a":1,"b":2,"c":3,"UNK":4}))
    rng=np.random.default_rng(42)
    for split,n in (("train",24),("val",8),("test",8)):
        a=rng.integers(1,4,size=(n,4),dtype=np.int32); a[:,-1]=0
        for k,v in (("X",a),("y",np.arange(n)%2),("len",np.full(n,3,dtype=np.int32))):
            np.save(data/f"{k}_{split}.npy",v)
    args=(data,root/"resumed",[42],torch.device("cpu"),8,2)
    assert run(*args,epoch_budget=1) is False
    assert not (root/"resumed"/"COMPLETE").exists()
    assert run(*args) is True
    assert run(data,root/"continuous",[42],torch.device("cpu"),8,2) is True
    r=root/"resumed"/"seed_42"; c=root/"continuous"/"seed_42"
    assert np.array_equal(np.load(r/"C4_scores.npy"),np.load(c/"C4_scores.npy"))
    assert json.loads((r/"metrics.json").read_text())["C4"]["permutation_score_check"]
    assert set(json.loads((r/"metrics.json").read_text()))=={"C4"}
    print("PASS: permutation invariance, epoch-boundary resume matches uninterrupted scores, C4 marker and invariance check")
