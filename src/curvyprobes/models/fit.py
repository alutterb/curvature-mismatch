"""Decoder fits (spec 5.4 models/fit.py): the sphere-projected decoder (Amendment 01), the anchor-field fit of the
production runner library and the probe-facing runner's fit_decoder, with their configuration passed in."""

import time
from typing import Any, Dict, cast

import numpy as np
import torch

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AEConfig, SplitConfig
from curvyprobes.data.sampling import split_indices
from curvyprobes.geometry.decoder import plain_decoder_curvature
from curvyprobes.models.autoencoder import PlainAutoEncoder, reconstruction_stats, train_plain_ae


class SphereProjectedDecoder(torch.nn.Module):
    """Amendment 01 (`pcp.DECODER_IMAGE_PROJECTION == "sphere"`): the decoder map whose
    curvature is differentiated is `F(z) / ||F(z)||`, so the decoder image lies in the unit
    sphere the L2-normalised data occupy and `H_rad == -d` identically. `.decoder` is the wrapped
    model's own decoder so `decoder_curvature.assert_c2_decoder` inspects the real activation
    modules; the parameters are the wrapped model's own, so `_assert_float64` sees the real dtype
    (construct this AFTER `model.eval().double()`)."""

    def __init__(self, model: PlainAutoEncoder) -> None:
        super().__init__()
        self.model = model
        self.decoder = model.decoder

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        F = self.model.decode(z)
        return cast(torch.Tensor, F / torch.linalg.norm(F, dim=-1, keepdim=True))


def fit_and_field_at_anchors(
    X: np.ndarray,
    d: int,
    anchor_idx: np.ndarray,
    in_dim: int,
    hidden: Any,
    activation: str,
    train_cfg: Dict[str, Any],
    max_epochs: int,
    torch_init_seed: int,
    split_seed: int,
    holdout_fraction: float,
    projection: str = prereg_stats.DECODER_IMAGE_PROJECTION,
) -> Dict[str, Any]:
    """`08_radial_curvature_decomposition_run.py`'s `fit_and_decompose` path, except
    `plain_decoder_curvature` and `model.decode` are evaluated at the ANCHOR latent codes only,
    never at all rows (D9-04's deliberate departure from Phase 7's `FIELD_EVALUATED_ON`
    convention). Passes the MODEL to `plain_decoder_curvature`, never a bound method, so its
    float64 guard runs. Returns `H_vec`, `image`, `metric_condition_number`,
    `var_explained` and the two wallclocks."""
    torch.manual_seed(torch_init_seed)
    model = PlainAutoEncoder(in_dim=in_dim, latent_dim=d, hidden=hidden, activation=activation)

    train_idx, holdout_idx = split_indices(X.shape[0], split_seed, holdout_fraction)
    x32 = torch.tensor(X, dtype=torch.float32)
    x64 = torch.tensor(X, dtype=torch.float64)
    x_train32 = x32[torch.as_tensor(train_idx, dtype=torch.long)]
    x_holdout64 = x64[torch.as_tensor(holdout_idx, dtype=torch.long)]

    cfg = dict(train_cfg)
    cfg["max_epochs"] = max_epochs
    t0 = time.monotonic()
    train_plain_ae(model, x_train32, cfg)
    wallclock_fit_s = time.monotonic() - t0

    model.eval().double()
    # Amendment 01: curvature (and the image handed to decompose_radial_tangential) is taken on
    # the sphere-projected decoder F/||F||. The fit, encoder, var_explained and anchor codes are
    # untouched. Built after .double() so the wrapper shares the float64 weights.
    curvature_model: PlainAutoEncoder | SphereProjectedDecoder = model
    if projection == "sphere":
        curvature_model = SphereProjectedDecoder(model).eval()
    anchor_idx_t = torch.as_tensor(np.asarray(anchor_idx), dtype=torch.long)
    x_anchor64 = x64[anchor_idx_t]
    with torch.no_grad():
        z_anchor = model.encode(x_anchor64)
        y_holdout = model(x_holdout64)["y"]
        image = curvature_model.decode(z_anchor).detach().cpu().numpy()

    recon = reconstruction_stats(x_holdout64, y_holdout)
    sig = float((torch.linalg.norm(x_holdout64, dim=1) ** 2).mean())
    var_explained = 1.0 - recon["mse_total"] / sig

    t0 = time.monotonic()
    field = plain_decoder_curvature(curvature_model, z_anchor)
    wallclock_field_s = time.monotonic() - t0

    H_vec = field["H_vec"].detach().cpu().numpy()
    metric_condition_number = field["metric_condition_number"].detach().cpu().numpy()

    return {
        "H_vec": H_vec,
        "image": image,
        "metric_condition_number": metric_condition_number,
        "var_explained": float(var_explained),
        "wallclock_fit_s": wallclock_fit_s,
        "wallclock_field_s": wallclock_field_s,
    }


def fit_decoder(
    X: np.ndarray,
    d: int,
    in_dim: int,
    max_epochs: int,
    device: str = "cpu",
    *,
    ae: AEConfig,
    split: SplitConfig,
    projection: str,
) -> Dict[str, Any]:
    """`fit_and_field_at_anchors`'s fit steps, returning the model so the Hessian can be taken.
    ``device`` other than "cpu" moves the model and tensors there; the CPU path is unchanged."""
    torch.manual_seed(ae.torch_init_seed)
    model = PlainAutoEncoder(in_dim=in_dim, latent_dim=d, hidden=ae.hidden, activation=ae.activation)
    train_idx, holdout_idx = split_indices(X.shape[0], split.split_seed, split.holdout_fraction)
    x32 = torch.tensor(X, dtype=torch.float32)
    x64 = torch.tensor(X, dtype=torch.float64)
    if device != "cpu":
        model = model.to(device)
        x32 = x32.to(device)
        x64 = x64.to(device)
    cfg = ae.train.as_cfg(max_epochs)
    t0 = time.monotonic()
    train_plain_ae(model, x32[torch.as_tensor(train_idx, dtype=torch.long, device=x32.device)], cfg)
    wall = time.monotonic() - t0
    model.eval().double()
    x_hold = x64[torch.as_tensor(holdout_idx, dtype=torch.long, device=x64.device)]
    with torch.no_grad():
        y_hold = model(x_hold)["y"]
    recon = reconstruction_stats(x_hold, y_hold)
    var_explained = 1.0 - recon["mse_total"] / float((torch.linalg.norm(x_hold, dim=1) ** 2).mean())
    curvature_model = SphereProjectedDecoder(model).eval() if projection == "sphere" else model
    return {
        "model": model,
        "curvature_model": curvature_model,
        "x64": x64,
        "var_explained": float(var_explained),
        "wallclock_fit_s": wall,
    }
