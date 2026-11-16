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


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-300))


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


def train_smooth_predictor(X: np.ndarray, y: np.ndarray, **kw: Any) -> Dict[str, Any]:
    """Returns phi at every row of X (NaN rows of y included), the train and held-out R^2 on the label's scale, the
    held-out row indices, the epochs run and the best epoch, and the configuration. Deterministic on CPU for a fixed seed and thread count."""
    t0 = time.monotonic()
    cfg = phi_cfg(**kw)
    seed, hidden, lr, batch_size, max_epochs, patience, holdout = (
        cfg[k] for k in ("seed", "hidden", "lr", "batch_size", "max_epochs", "patience", "holdout")
    )
    weight_decay = cfg["weight_decay"]
    y = np.asarray(y, dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(y))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(fin)
    n_hold = max(1, int(round(holdout * perm.size)))
    hold, train = perm[:n_hold], perm[n_hold:]
    mu, sd = X[train].mean(axis=0), X[train].std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    y_mu, y_sd = float(y[train].mean()), float(y[train].std()) or 1.0
    Xs = torch.as_tensor((X - mu) / sd, dtype=torch.float32)
    ys = torch.as_tensor((y - y_mu) / y_sd, dtype=torch.float32)
    tr_idx = torch.as_tensor(train, dtype=torch.long)
    ho_idx = torch.as_tensor(hold, dtype=torch.long)
    torch.manual_seed(seed)
    model = mlp_stack(X.shape[1], hidden, 1, "silu")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    best_mse, best_state, best_epoch, since_best, epochs = float("inf"), copy.deepcopy(model.state_dict()), 0, 0, 0

    X_ho, y_ho = Xs[ho_idx], ys[ho_idx]

    def holdout_mse() -> float:
        model.eval()
        with torch.no_grad():
            return float(((model(X_ho).squeeze(-1) - y_ho) ** 2).mean())

    for epoch in range(1, max_epochs + 1):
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
            best_mse, best_state, best_epoch, since_best = mse, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            since_best += 1
            if since_best >= patience:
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
