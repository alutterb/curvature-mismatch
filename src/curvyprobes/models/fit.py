"""Decoder fits (spec 5.4 models/fit.py): the sphere-projected decoder (Amendment 01), the anchor-field fit of the
production runner library and the probe-facing runner's fit_decoder, with their configuration passed in."""

import time
from typing import Any, Dict, Sequence, cast

import numpy as np
import torch

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AEConfig, SplitConfig
from curvyprobes.data.sampling import split_indices
from curvyprobes.geometry.decoder import plain_decoder_curvature
from curvyprobes.models.autoencoder import PlainAutoEncoder, reconstruction_stats, train_plain_ae


class SphereProjectedDecoder(torch.nn.Module):
    """Amendment 01 (`pcp.DECODER_IMAGE_PROJECTION == "sphere"`): the decoder map whose curvature is differentiated is
    `F(z) / ||F(z)||`, so the decoder image lies in the unit sphere the L2-normalised data occupy and `H_rad == -d`
    identically. `.decoder` is the wrapped model's own decoder so `decoder_curvature.assert_c2_decoder` inspects the real
    activation modules; the parameters are the wrapped model's own, so `_assert_float64` sees the real dtype (construct
    this AFTER `model.eval().double()`).
    """

    def __init__(self, model: PlainAutoEncoder) -> None:
        super().__init__()
        self.model = model
        self.decoder = model.decoder

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        F = self.model.decode(z)
        return cast(torch.Tensor, F / torch.linalg.norm(F, dim=-1, keepdim=True))


def _fit(
    X: np.ndarray,
    d: int,
    in_dim: int,
    hidden: Sequence[int],
    activation: str,
    cfg: Dict[str, Any],
    torch_init_seed: int,
    split_seed: int,
    holdout_fraction: float,
    projection: str,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Seed, build and train the plain autoencoder on the train split; score it on the holdout; wrap for curvature."""
    torch.manual_seed(torch_init_seed)
    model = PlainAutoEncoder(in_dim=in_dim, latent_dim=d, hidden=hidden, activation=activation)
    train_idx, holdout_idx = split_indices(X.shape[0], split_seed, holdout_fraction)
    x32 = torch.tensor(X, dtype=torch.float32)
    x64 = torch.tensor(X, dtype=torch.float64)
    if device != "cpu":
        model = model.to(device)
        x32 = x32.to(device)
        x64 = x64.to(device)

    t0 = time.monotonic()
    train_plain_ae(model, x32[torch.as_tensor(train_idx, dtype=torch.long, device=x32.device)], cfg)
    wallclock_fit_s = time.monotonic() - t0

    model.eval().double()
    x_hold = x64[torch.as_tensor(holdout_idx, dtype=torch.long, device=x64.device)]
    with torch.no_grad():
        y_hold = model(x_hold)["y"]
    mean_sq_norm = float((torch.linalg.norm(x_hold, dim=1) ** 2).mean())
    var_explained = 1.0 - reconstruction_stats(x_hold, y_hold)["mse_total"] / mean_sq_norm

    # built after .double() so the wrapper shares the float64 weights
    curvature_model = SphereProjectedDecoder(model).eval() if projection == "sphere" else model
    return {
        "model": model,
        "curvature_model": curvature_model,
        "x64": x64,
        "var_explained": float(var_explained),
        "wallclock_fit_s": wallclock_fit_s,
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
    """The fit steps of `fit_and_field_at_anchors`, returning the model so the Hessian can be taken. A `device` other
    than "cpu" moves the model and tensors there; the CPU path is unchanged."""
    return _fit(
        X,
        d,
        in_dim,
        ae.hidden,
        ae.activation,
        ae.train.as_cfg(max_epochs),
        ae.torch_init_seed,
        split.split_seed,
        split.holdout_fraction,
        projection,
        device,
    )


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
    """Fit the decoder, then its mean-curvature field and image at the anchor rows.

    `08_radial_curvature_decomposition_run.py`'s `fit_and_decompose` path, except `plain_decoder_curvature` and
    `model.decode` are evaluated at the ANCHOR latent codes only, never at all rows (D9-04's deliberate departure
    from Phase 7's `FIELD_EVALUATED_ON` convention).

    Amendment 01: curvature (and the image handed to decompose_radial_tangential) is taken on the sphere-projected
    decoder F/||F||. The fit, encoder, var_explained and anchor codes are untouched.
    """
    cfg = dict(train_cfg)
    cfg["max_epochs"] = max_epochs
    fit = _fit(X, d, in_dim, hidden, activation, cfg, torch_init_seed, split_seed, holdout_fraction, projection, "cpu")
    model = fit["model"]
    curvature_model = fit["curvature_model"]

    x_anchor64 = fit["x64"][torch.as_tensor(np.asarray(anchor_idx), dtype=torch.long)]
    with torch.no_grad():
        z_anchor = model.encode(x_anchor64)
        image = curvature_model.decode(z_anchor).detach().cpu().numpy()

    t0 = time.monotonic()
    field = plain_decoder_curvature(curvature_model, z_anchor)  # the model object, so its float64 guard runs
    wallclock_field_s = time.monotonic() - t0
    return {
        "H_vec": field["H_vec"].detach().cpu().numpy(),
        "image": image,
        "metric_condition_number": field["metric_condition_number"].detach().cpu().numpy(),
        "var_explained": fit["var_explained"],
        "wallclock_fit_s": fit["wallclock_fit_s"],
        "wallclock_field_s": wallclock_field_s,
    }
