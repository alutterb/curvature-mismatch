"""Curvature of a decoder by autodiff (spec 5.4 geometry/decoder.py): the C2 and float64 guards and the chunk padding of
pu_manifold/chart_curvature.py, the decoder guard, map and exact mean-curvature field of
pu_manifold/decoder_curvature.py. The runner-file geometry (decoder_geometry, forward mode, stored arrays) joins at
step 8.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch.func import hessian, jacfwd, jacrev, vmap

from curvyprobes.geometry.algebra import fundamental_forms
from curvyprobes.geometry.conventions import CURVATURE_CONVENTION, VMAP_CHUNK, ZERO_SECOND_DERIVATIVE_ACTIVATIONS


__all__ = ["CURVATURE_CONVENTION", "VMAP_CHUNK", "ZERO_SECOND_DERIVATIVE_ACTIVATIONS", "_assert_float64",
           "_pad_to_chunk", "assert_c2_activation", "assert_c2_decoder", "decoder_geometry", "geometry_forward_mode",
           "geometry_from_arrays", "plain_decoder_curvature", "plain_decoder_map", "scored_geometry"]

_NOT_C2 = (
    "A piecewise-linear (or C1-but-not-C2) activation has a second derivative that is a sum of Dirac deltas at its "
    "kinks, numerically zero everywhere autodiff evaluates it, so the entire second fundamental form would come back "
    "as exactly 0.0 and read as a flat manifold instead of raising."
)
_ZERO_II = (
    "a zero-second-derivative activation would return an identically-zero second fundamental form rather than raising."
)


def assert_c2_activation(model: Any) -> str:
    """Raise unless model.activation is C2-smooth; return its lower-cased name.

    A piecewise-linear activation's second derivative is a sum of Dirac deltas at the kinks, which autodiff evaluates
    as exactly zero, so differentiating does not fail but returns II = 0 everywhere (reads as flat). The check reads
    the recorded activation attribute, not the cache stem, and raises instead of warning (a warning inside a batch
    runner goes unseen).
    """
    if not hasattr(model, "activation"):
        raise ValueError(
            "assert_c2_activation: model has no 'activation' attribute, so its smoothness cannot be confirmed. "
            f"Refusing to differentiate an unknown decoder twice -- {_ZERO_II}"
        )
    name = str(model.activation).lower()
    if name in ZERO_SECOND_DERIVATIVE_ACTIVATIONS:
        raise ValueError(
            f"assert_c2_activation: refusing to compute curvature through a decoder with activation {name!r}. "
            f"{_NOT_C2} The sealed 02.2 fits use 'silu' precisely so that this arm is possible; activation {name!r} "
            "is reachable only for the CAE-06 ReLU control fit, which is not a curvature-bearing model."
        )
    return name


def _assert_float64(model: Any, z_chart: torch.Tensor) -> None:
    """Chart curvature runs in float64: cae.py fits persist as float64, and float32 Hessians of a three-hidden-layer
    MLP lose several digits."""
    if z_chart.dtype != torch.float64:
        raise ValueError(
            f"chart curvature runs in float64 throughout; got z_chart.dtype={z_chart.dtype}. Second derivatives are "
            "where float32 noise shows. Pass z_chart.double()."
        )
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        p = next(iter(parameters()), None)
        if p is not None and p.dtype != torch.float64:
            raise ValueError(
                f"chart curvature runs in float64 throughout; the decoder carries {p.dtype} parameters. Call "
                "model.double() before differentiating -- the sealed 02.2 fits persist as float64 arrays, so this is "
                "a reload precision loss, not an inherent limit."
            )


def _pad_to_chunk(rows: torch.Tensor) -> torch.Tensor:
    """Pad a short final chunk up to VMAP_CHUNK by repeating its last row (the caller discards the padding)."""
    missing = VMAP_CHUNK - rows.shape[0]
    if missing <= 0:
        return rows
    return torch.cat([rows, rows[-1:].repeat(missing, 1)], dim=0)


def assert_c2_decoder(model: Any) -> str:
    """Raise unless every activation of the decoder is C2; return the activation name(s).

    Uses model.activation when recorded, else inspects the decoder's modules (Linear layers skipped). A decoder of
    linear layers only, or a closed-form map, is C2 by construction ("no-activation-modules").
    """
    if hasattr(model, "activation"):
        return assert_c2_activation(model)
    decoder = getattr(model, "decoder", model)
    if not callable(getattr(decoder, "modules", None)):
        raise ValueError(
            f"assert_c2_decoder: {type(model).__name__!r} has neither an 'activation' attribute nor a decoder exposing "
            f"'.modules()'. Refusing to differentiate an uninspectable decoder twice -- {_ZERO_II}"
        )
    names = {type(m).__name__.lower() for m in decoder.modules()
             if m is not decoder and not isinstance(m, torch.nn.Linear)}
    bad = names & ZERO_SECOND_DERIVATIVE_ACTIVATIONS
    if bad:
        offending = sorted(bad)[0]
        raise ValueError(
            f"assert_c2_decoder: refusing to compute curvature through a decoder with activation {offending!r}. "
            f"{_NOT_C2}"
        )
    return ", ".join(sorted(names)) if names else "no-activation-modules"


def plain_decoder_map(model: Any) -> Callable[[torch.Tensor], torch.Tensor]:
    """decode_one(z): one (latent_dim,) vector to one (out_dim,) point through model.decode only.

    model.forward is deliberately never wrapped: PlainAutoEncoder.forward returns {"z", "y"} and re-derives z from x,
    so differentiating it would measure the encoder-composed round trip (the same warning
    chart_curvature.chart_decoder_map carries about cae._decode_through_chart).
    """

    def decode_one(z: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = model.decode(z.unsqueeze(0)).squeeze(0)
        return out

    return decode_one


def plain_decoder_curvature(model: Any, z: torch.Tensor) -> dict[str, Any]:
    """Exact mean-curvature vector of the manifold parameterised by the decoder alone, at each row of z.

    Same computation as chart_curvature.chart_mean_curvature: a d x d solve, trace first then project, never an
    explicit (out_dim, out_dim) projector or a stored II tensor (151 MB per chunk at out_dim 768):

        J    = D F(z)                            (out_dim, latent_dim)
        g    = J^T J                             (latent_dim, latent_dim) pullback metric
        P_N  = I - J g^-1 J^T                    normal projector
        II   = P_N D^2 F(z)                      second fundamental form
        H    = tr_g(II) = sum_jk g^jk II_jk      (out_dim,)
    """
    activation = assert_c2_decoder(model)
    _assert_float64(model, z)
    if z.ndim != 2:
        raise ValueError(f"plain_decoder_curvature: z must be (batch, latent_dim); got shape {tuple(z.shape)}.")
    batch, latent_dim = z.shape
    if batch == 0:
        raise ValueError("plain_decoder_curvature: z is empty; nothing to differentiate.")
    decode_one = plain_decoder_map(model)
    with torch.no_grad():
        probe = decode_one(z[0])
    if probe.ndim != 1:
        raise ValueError(
            "plain_decoder_curvature: the decoder map must send a (latent_dim,) tensor to a (out_dim,) tensor; it "
            f"returned shape {tuple(probe.shape)}."
        )
    out_dim = int(probe.shape[0])
    H_chunks, cond_chunks = [], []
    for start in range(0, batch, VMAP_CHUNK):
        real = z[start:start + VMAP_CHUNK]
        n_real = real.shape[0]
        chunk = _pad_to_chunk(real)
        J = vmap(jacrev(decode_one))(chunk)
        Hess = vmap(hessian(decode_one))(chunk)
        g = torch.einsum("boi,boj->bij", J, J)
        eye_d = torch.eye(latent_dim, dtype=g.dtype, device=g.device).expand(VMAP_CHUNK, latent_dim, latent_dim)
        g_inv = torch.linalg.solve(g, eye_d)
        raw = torch.einsum("bjk,bojk->bo", g_inv, Hess)  # tr_g of D^2 F
        alpha = torch.linalg.solve(g, torch.einsum("boi,bo->bi", J, raw).unsqueeze(-1)).squeeze(-1)
        H_chunks.append((raw - torch.einsum("boi,bi->bo", J, alpha))[:n_real].detach())
        cond_chunks.append(torch.linalg.cond(g)[:n_real].detach())
    H_vec = torch.cat(H_chunks)
    return {
        "H_vec": H_vec,
        "H_norm": torch.linalg.norm(H_vec, dim=-1),
        "metric_condition_number": torch.cat(cond_chunks),
        "jacobian_shape": (batch, out_dim, latent_dim),
        "hessian_shape": (batch, out_dim, latent_dim, latent_dim),
        "activation": activation,
        "curvature_convention": CURVATURE_CONVENTION,
    }


def decoder_geometry(curvature_model: Any, z: torch.Tensor, forward_mode: bool = False) -> dict[str, np.ndarray]:
    """J (b, D, d), Hess (b, D, d, d) and image (b, D) of curvature_model.decode at latent codes z by torch.func in the
    sealed VMAP_CHUNK width, then the fundamental forms.

    forward_mode=False is the original reverse-mode path (jacrev, hessian); forward_mode=True takes both derivatives
    forward (jacfwd, jacfwd(jacfwd)): with d << D the intermediates are O(b d^2 D), never O(b D^2), so a D = 4096
    decoder fits on a GPU; same quantities, rounding differs.
    """
    decode_one = plain_decoder_map(curvature_model)
    if forward_mode:
        jac_fn, hess_fn = jacfwd(decode_one), jacfwd(jacfwd(decode_one))
    else:
        jac_fn, hess_fn = jacrev(decode_one), hessian(decode_one)
    Js, Hs = [], []
    for start in range(0, z.shape[0], VMAP_CHUNK):
        real = z[start:start + VMAP_CHUNK]
        n_real = real.shape[0]
        chunk = _pad_to_chunk(real)
        Js.append(vmap(jac_fn)(chunk)[:n_real].detach().cpu().numpy())
        Hs.append(vmap(hess_fn)(chunk)[:n_real].detach().cpu().numpy())
    J = np.concatenate(Js)
    Hess = np.concatenate(Hs)
    with torch.no_grad():
        image = curvature_model.decode(z).detach().cpu().numpy()
    ff = fundamental_forms(J, Hess)
    return {"J": J, "Hess": Hess, "image": image, "g": ff["g"], "ginv": ff["ginv"], "II": ff["II"], "H": ff["H"],
            "cond_g": np.linalg.cond(ff["g"])}


def geometry_forward_mode(device: str) -> bool:
    """CPU keeps reverse mode; a GPU run takes forward mode."""
    return device != "cpu"


def scored_geometry(geo: dict[str, np.ndarray], device: str) -> dict[str, np.ndarray]:
    """The geometry a run scores: geo itself on CPU; on GPU recomputed from the float32 arrays it saves, so the saved
    npz and the record agree bit for bit."""
    if device == "cpu":
        return geo
    return geometry_from_arrays(geo["J"].astype(np.float32), geo["Hess"].astype(np.float32),
                                geo["image"].astype(np.float32))


def geometry_from_arrays(J: np.ndarray, Hess: np.ndarray, image: np.ndarray) -> dict[str, np.ndarray]:
    """The decoder_geometry algebra from stored arrays, in float64."""
    J, Hess, image = J.astype(np.float64), Hess.astype(np.float64), image.astype(np.float64)
    ff = fundamental_forms(J, Hess)
    return {"J": J, "Hess": Hess, "image": image, "g": ff["g"], "ginv": ff["ginv"], "II": ff["II"], "H": ff["H"]}
