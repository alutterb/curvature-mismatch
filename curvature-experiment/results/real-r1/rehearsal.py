"""Dress rehearsal of the real-r1 command with stand-in labels: a label-free, known-answer run of the label stage.

The real ViT-B embeddings, the decoder's geometry at all 512 anchors, and four labels we write ourselves in place of
the real ones, so that the label stage runs at full size, and returns answers we know, before the one run on real
labels (PREREGISTRATION.md, Clarification 2). No real label is read. The stand-ins:

  twinlike      a random linear function of the embedding plus noise: no curvature of its own, so label = twin
  own           a linear function plus 0.3 of a planted even quadratic of the decoder latent, plus noise: below its twin
  own_missing   the same kind with other draws, 7.5% of its rows missing and mixed fold penalties
  principal     the 8th principal direction plus noise: nearly flat in the chart, so its ratios cannot be read

    python curvature-experiment/results/real-r1/rehearsal.py <embeddings.npz> <decoder_d16_seed0.pt> <out directory> [threads]

Writes <out>/alpha_standin.jsonl (the stand-ins' fold penalties and out-of-fold R^2, in the form of the committed
alpha-select record) and <out>/records/real_r1_vit_base_d16.{jsonl,npz}. About half an hour at 8 threads.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from curvyprobes.experiments.planted_k2 import K2Config, plant
from threadpoolctl import threadpool_limits

from curvyprobes.config.schema import AEConfig
from curvyprobes.experiments import real_r1 as rr
from curvyprobes.experiments import real_r1_fit as rf
from curvyprobes.models.autoencoder import PlainAutoEncoder


X_PATH, W_PATH, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 8
out.mkdir(parents=True, exist_ok=True)
NAMES = ("twinlike", "own", "own_missing", "principal")
cfg = rr.RunConfig(labels=NAMES)

with threadpool_limits(limits=threads):
    torch.set_num_threads(threads)
    X = np.asarray(np.load(X_PATH)["X"], dtype=np.float64)
    n, D = X.shape
    rng = np.random.default_rng(20261299)
    ae = AEConfig()
    model = PlainAutoEncoder(in_dim=D, latent_dim=16, hidden=ae.hidden, activation=ae.activation)
    model.load_state_dict(torch.load(W_PATH, map_location="cpu", weights_only=True))
    with torch.no_grad():
        Z = model.eval().double().encode(torch.as_tensor(X, dtype=torch.float64)).numpy()
    even = plant(Z, X, K2Config(n_draws=2))[0][:, :2]
    lin = rf.standardise(X @ rng.standard_normal((D, 3)))
    Xc = X - X.mean(0)
    w, E = np.linalg.eigh(Xc.T @ Xc)
    pc8 = rf.standardise(X @ E[:, np.argsort(w)[::-1][7]])
    noise = rng.standard_normal((n, 4))
    labels = {
        "twinlike": lin[:, 0] + 0.7 * noise[:, 0],
        "own": rf.standardise(lin[:, 1] + 0.3 * even[:, 0]) + 0.7 * noise[:, 1],
        "own_missing": rf.standardise(lin[:, 2] + 0.3 * even[:, 1]) + 0.7 * noise[:, 2],
        "principal": pc8 + 0.7 * noise[:, 3],
    }
    labels["own_missing"][rng.permutation(n)[: int(0.075 * n)]] = np.nan
    folds = {name: (10.0**-0.5,) * 5 for name in NAMES}
    folds["own_missing"] = (10.0**-0.5, 1.0, 10.0**-0.5, 1.0, 10.0**-0.5)
    rows = [{"row": "environment", "n": n, "in_dim": D}]
    for name in NAMES:
        y = labels[name]
        fin = np.isfinite(y)
        p = rf.oof_probe(X[fin], y[fin, None], [folds[name]], cfg.r1)[0, :, 0]
        rows.append({"row": "result", "label": name, "alpha_star": 10.0**-0.5, "fold_alphas": list(folds[name]), "oof_r2": rf.r2(y[fin], p)})
        print(name, "oof R2", round(rows[-1]["oof_r2"], 4), flush=True)
    table = out / "alpha_standin.jsonl"
    table.write_text("".join(json.dumps(r) + "\n" for r in rows))

args = rr.build_parser().parse_args(
    ["--encoder", "vit_base", "--embeddings", X_PATH, "--decoder-weights", W_PATH, "--stage", "all", "--labels", ",".join(NAMES),
     "--alpha-table", str(table), "--out", str(out / "records"), "--threads", str(threads)]
)
print(rr.run(args, cfg, labels), flush=True)
