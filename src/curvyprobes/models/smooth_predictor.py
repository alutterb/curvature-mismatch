"""A smooth predictor phi(x) of a label from the embedding (experiments/hessian_denoise.py, ``--phi-hessian``): a small
SiLU MLP with weight decay, trained on a fixed random share of the finite rows with early stopping on the held-out
rest, then evaluated at every row. The held-out R^2 is the quality bar; the local quadratic of phi is the denoised
label Hessian. [torch]"""

import copy
import time
from typing import Any, Dict, Sequence

import numpy as np
import torch

from curvyprobes.models.autoencoder import mlp_stack


PHI_SEED = 20261106


def phi_cfg(
    seed: int = PHI_SEED,
    hidden: Sequence[int] = (256, 256),
    weight_decay: float = 1e-2,
    lr: float = 1e-3,
    batch_size: int = 1024,
    max_epochs: int = 200,
    patience: int = 10,
    holdout: float = 0.2,
) -> Dict[str, Any]:
    """The predictor's configuration as recorded (defaults = the production settings)."""
    return {
        "seed": seed,
        "hidden": list(hidden),
        "activation": "silu",
        "weight_decay": weight_decay,
        "lr": lr,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "holdout": holdout,
        "optimizer": "AdamW",
        "input_standardised": True,
        "target_zscored": True,
    }


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-300))


def train_smooth_predictor(X: np.ndarray, y: np.ndarray, **kw: Any) -> Dict[str, Any]:
    """Fit phi on the finite labels of `y` and evaluate it at every row of `X` (NaN-label rows included).
    Deterministic on CPU for a fixed seed and thread count."""
    cfg = phi_cfg(**kw)
    seed = cfg["seed"]
    batch_size = cfg["batch_size"]
    t0 = time.monotonic()

    y = np.asarray(y, dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(y))
    perm = np.random.default_rng(seed).permutation(fin)
    n_hold = max(1, int(round(cfg["holdout"] * perm.size)))
    hold, train = perm[:n_hold], perm[n_hold:]

    # standardised inputs, z-scored target, both with train-row statistics
    mu, sd = X[train].mean(axis=0), X[train].std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    y_mu = float(y[train].mean())
    y_sd = float(y[train].std()) or 1.0
    Xs = torch.as_tensor((X - mu) / sd, dtype=torch.float32)
    ys = torch.as_tensor((y - y_mu) / y_sd, dtype=torch.float32)
    tr_idx = torch.as_tensor(train, dtype=torch.long)
    ho_idx = torch.as_tensor(hold, dtype=torch.long)

    torch.manual_seed(seed)
    model = mlp_stack(X.shape[1], cfg["hidden"], 1, "silu")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)

    def holdout_mse() -> float:
        model.eval()
        with torch.no_grad():
            return float(((model(Xs[ho_idx]).squeeze(-1) - ys[ho_idx]) ** 2).mean())

    best_mse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    since_best = 0
    epochs = 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        order = tr_idx[torch.randperm(tr_idx.numel(), generator=gen)]
        for s in range(0, order.numel(), batch_size):
            b = order[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = ((model(Xs[b]).squeeze(-1) - ys[b]) ** 2).mean()
            loss.backward()
            opt.step()
        epochs = epoch
        mse = holdout_mse()
        if mse < best_mse:
            best_mse = mse
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            since_best = 0
        else:
            since_best += 1
            if since_best >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(Xs[s : s + 8192]).squeeze(-1) for s in range(0, Xs.shape[0], 8192)])
    phi = out.double().numpy() * y_sd + y_mu
    return {
        "phi": phi,
        "r2_train": _r2(y[train], phi[train]),
        "r2_holdout": _r2(y[hold], phi[hold]),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "n_train": int(train.size),
        "n_holdout": int(hold.size),
        "holdout_idx": hold,
        "wallclock_s": time.monotonic() - t0,
        "cfg": cfg,
    }
