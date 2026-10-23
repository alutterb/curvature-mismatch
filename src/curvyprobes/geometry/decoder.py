"""Curvature of a decoder by autodiff (spec 5.4 geometry/decoder.py): the C2 and float64 guards and the chunk padding of
pu_manifold/chart_curvature.py, the decoder guard, map and exact mean-curvature field of
pu_manifold/decoder_curvature.py. The runner-file geometry (decoder_geometry, forward mode, stored arrays) joins at
step 8."""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Protocol, cast

import numpy as np
import torch
from torch.func import hessian, jacfwd, jacrev, vmap

from curvyprobes.geometry.conventions import CURVATURE_CONVENTION, VMAP_CHUNK, ZERO_SECOND_DERIVATIVE_ACTIVATIONS


if TYPE_CHECKING:

    class Decodes(Protocol):
        """What decoder_geometry calls: the decoder map z -> image (a fitted decoder or a fixture generator)."""

        def decode(self, z: torch.Tensor) -> torch.Tensor: ...


def assert_c2_activation(model: Any) -> str:
    """Raise ``ValueError`` naming the activation unless ``model.activation`` is C2-smooth.

    RESEARCH Pitfall 4 and threat T-02.5-06. A piecewise-linear activation's second
    derivative is a sum of Dirac deltas at the kinks, which is numerically **exactly zero**
    everywhere autodiff evaluates it. Differentiating such a decoder does not fail: it
    returns a second fundamental form of exactly ``0.0`` at every point, which reads
    downstream as a perfectly flat manifold. That is a silent wrong answer, and it is the
    single most dangerous failure mode in this module.

    Pitfall 4's own stated mitigation is to confirm this at load time by checking the
    recorded attribute rather than trusting the cache stem name; implemented exactly that
    way here. This function RAISES rather than warning, because a warning emitted inside a
    batch runner is a silent failure with extra steps.

    Returns the (lower-cased) activation name on success, so a caller can record it.
    """
    if not hasattr(model, "activation"):
        raise ValueError(
            "assert_c2_activation: model has no 'activation' attribute, so its smoothness "
            "cannot be confirmed. Refusing to differentiate an unknown decoder twice -- a "
            "zero-second-derivative activation would return an identically-zero second "
            "fundamental form rather than raising."
        )
    name = str(model.activation).lower()
    if name in ZERO_SECOND_DERIVATIVE_ACTIVATIONS:
        raise ValueError(
            f"assert_c2_activation: refusing to compute curvature through a decoder with "
            f"activation {name!r}. A piecewise-linear (or C1-but-not-C2) activation has a "
            f"second derivative that is a sum of Dirac deltas at its kinks, numerically zero "
            f"everywhere autodiff evaluates it, so the entire second fundamental form would "
            f"come back as exactly 0.0 and read as a flat manifold instead of raising. The "
            f"sealed 02.2 fits use 'silu' precisely so that this arm is possible; "
            f"activation {name!r} is reachable only for the CAE-06 ReLU control fit, which is "
            f"not a curvature-bearing model."
        )
    return name


def _assert_float64(model: Any, z_chart: torch.Tensor) -> None:
    """Refuse to run in float32. ``cae.py``'s fits persist as float64 arrays, and second
    derivatives are exactly where float32 noise shows up first; a float32 Hessian of a
    three-hidden-layer MLP loses several digits before the normal projection even starts.
    Raising names the fix (``model.double()``) rather than silently degrading precision on a
    number that ends up in a verdict."""
    if z_chart.dtype != torch.float64:
        raise ValueError(
            f"chart curvature runs in float64 throughout; got z_chart.dtype={z_chart.dtype}. "
            f"Second derivatives are where float32 noise shows. Pass z_chart.double()."
        )
    params = getattr(model, "parameters", None)
    if callable(params):
        for p in params():
            if p.dtype != torch.float64:
                raise ValueError(
                    f"chart curvature runs in float64 throughout; the decoder carries "
                    f"{p.dtype} parameters. Call model.double() before differentiating -- "
                    f"the sealed 02.2 fits persist as float64 arrays, so this is a reload "
                    f"precision loss, not an inherent limit."
                )
            break


def _pad_to_chunk(rows: torch.Tensor) -> torch.Tensor:
    """Pad a short final chunk up to :data:`VMAP_CHUNK` by repeating its last row. The
    padding is discarded by the caller; see :data:`VMAP_CHUNK` for why a row's result does
    not depend on which rows share its chunk."""
    missing = VMAP_CHUNK - rows.shape[0]
    if missing <= 0:
        return rows
    return torch.cat([rows, rows[-1:].repeat(missing, 1)], dim=0)


def assert_c2_decoder(model: Any) -> str:
    """Raise ``ValueError`` unless ``model``'s decoder is built entirely from C2-smooth
    activations, and return a description of what was checked on success.

    Two branches:

    1. ``model`` has an ``.activation`` attribute (the ``cae.ChartAutoEncoder`` shape, and
       any duck-typed fixture that mimics it): delegate to the sealed
       ``chart_curvature.assert_c2_activation(model)`` and return its result UNCHANGED, so
       CAE-shaped models keep the sealed behaviour exactly; this module never re-derives
       that check.
    2. ``model`` has no ``.activation`` attribute (``cae.PlainAutoEncoder``'s actual shape,
       verified during planning): inspect the decoder's own modules instead.
       ``getattr(model, "decoder", model)`` is required to expose ``.modules()``, raising
       ``ValueError`` naming the model type if it does not, the same "refuse to
       differentiate an uninspectable decoder twice" posture the sealed guard takes for a
       missing attribute. Every submodule that is not the container itself and not
       ``torch.nn.Linear`` contributes its lower-cased class name to a collected set; if
       any collected name is in the sealed ``ZERO_SECOND_DERIVATIVE_ACTIVATIONS``
       frozenset, raise ``ValueError`` naming the offending activation. On success, return
       the sorted, comma-joined collected names, or the literal ``"no-activation-modules"``
       when the set is empty (a decoder built only from linear layers, or a closed-form
       map with no ``nn.Module`` activation at all, is C2 by construction).
    """
    if hasattr(model, "activation"):
        return assert_c2_activation(model)

    decoder = getattr(model, "decoder", model)
    modules_fn = getattr(decoder, "modules", None)
    if not callable(modules_fn):
        raise ValueError(
            f"assert_c2_decoder: {type(model).__name__!r} has neither an 'activation' "
            f"attribute nor a decoder exposing '.modules()'. Refusing to differentiate an "
            f"uninspectable decoder twice -- a zero-second-derivative activation would "
            f"return an identically-zero second fundamental form rather than raising."
        )

    names = set()
    for m in modules_fn():
        if m is decoder or isinstance(m, torch.nn.Linear):
            continue
        names.add(type(m).__name__.lower())

    bad = names & ZERO_SECOND_DERIVATIVE_ACTIVATIONS
    if bad:
        offending = sorted(bad)[0]
        raise ValueError(
            f"assert_c2_decoder: refusing to compute curvature through a decoder with "
            f"activation {offending!r}. A piecewise-linear (or C1-but-not-C2) activation "
            f"has a second derivative that is a sum of Dirac deltas at its kinks, "
            f"numerically zero everywhere autodiff evaluates it, so the entire second "
            f"fundamental form would come back as exactly 0.0 and read as a flat manifold "
            f"instead of raising."
        )
    return ", ".join(sorted(names)) if names else "no-activation-modules"


def plain_decoder_map(model: Any) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``decode_one(z)``: a single ``(latent_dim,)`` latent vector to a single
    ``(out_dim,)`` ambient point, via ``model.decode(z.unsqueeze(0)).squeeze(0)``.

    ``model.forward`` is deliberately never wrapped here. ``PlainAutoEncoder.forward``
    returns the dict ``{"z": ..., "y": ...}`` and re-derives ``z`` internally from ``x``,
    so differentiating it would measure the curvature of the encoder-composed round-trip
    map rather than of the decoder's own image manifold, the same warning
    ``chart_curvature.chart_decoder_map`` carries about ``cae._decode_through_chart``.
    Only ``model.decode`` is ever called by the returned closure.
    """

    def decode_one(z: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, model.decode(z.unsqueeze(0)).squeeze(0))

    return decode_one


def plain_decoder_curvature(model: Any, z: torch.Tensor) -> Dict[str, Any]:
    """Exact mean curvature vector of the manifold parameterized by ``model``'s decoder
    alone, at each latent coordinate in ``z``.

    Mirrors ``chart_curvature.chart_mean_curvature``'s body exactly (A-03): the ``d x d``
    solve, trace-first-then-project form, never an explicit ``(out_dim, out_dim)``
    projector or a materialized second-fundamental-form tensor; at the PU regime's
    ``out_dim = 768`` that would be 151 MB of float64 per chunk.

        J    = D F(z)                            (out_dim, latent_dim)
        g    = J^T J                             (latent_dim, latent_dim) pullback metric
        P_N  = I - J g^-1 J^T                    normal projector
        II   = P_N D^2 F(z)                      second fundamental form
        H    = tr_g(II) = sum_jk g^jk II_jk      (out_dim,)

    Guard order: :func:`assert_c2_decoder` first, then ``_assert_float64`` (imported
    unchanged from ``chart_curvature``; its message names ``z_chart`` because it is the
    sealed guard reused verbatim rather than forked; the fix it names, ``model.double()``,
    is correct here too).

    Returns a dict with the same keys ``chart_mean_curvature`` returns minus ``chart_idx``,
    which has no meaning for a decoder with no chart index:

      ``"H_vec"``                    ``(batch, out_dim)``  mean curvature vectors, ``tr_g(II)``
      ``"H_norm"``                   ``(batch,)``          ``||H||``
      ``"metric_condition_number"``  ``(batch,)``          ``cond(g)`` per point
      ``"jacobian_shape"``           tuple                 as produced, for the shape assertion
      ``"hessian_shape"``            tuple                 as produced, for the shape assertion
      ``"activation"``                                     :func:`assert_c2_decoder`'s return
      ``"curvature_convention"``                            this module's ``CURVATURE_CONVENTION``

    Runs in float64 throughout; ``_assert_float64`` refuses anything else.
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
            f"plain_decoder_curvature: the decoder map must send a (latent_dim,) tensor to "
            f"a (out_dim,) tensor; it returned shape {tuple(probe.shape)}."
        )
    out_dim = int(probe.shape[0])

    H_parts = []
    cond_parts = []
    jacobian_shape = (batch, out_dim, latent_dim)
    hessian_shape = (batch, out_dim, latent_dim, latent_dim)
    for start in range(0, batch, VMAP_CHUNK):
        real = z[start : start + VMAP_CHUNK]
        n_real = real.shape[0]
        chunk = _pad_to_chunk(real)

        J = vmap(jacrev(decode_one))(chunk)
        if tuple(J.shape) != (VMAP_CHUNK, out_dim, latent_dim):
            raise ValueError(
                f"plain_decoder_curvature: expected Jacobian of shape "
                f"{(VMAP_CHUNK, out_dim, latent_dim)}, got {tuple(J.shape)}. torch.func's "
                f"transform composition returned something other than a per-point "
                f"Jacobian."
            )

        Hess = vmap(hessian(decode_one))(chunk)
        if tuple(Hess.shape) != (VMAP_CHUNK, out_dim, latent_dim, latent_dim):
            raise ValueError(
                f"plain_decoder_curvature: expected Hessian of shape "
                f"{(VMAP_CHUNK, out_dim, latent_dim, latent_dim)}, got "
                f"{tuple(Hess.shape)}. A Jacobian-shaped result here is the exact warning "
                f"sign that jacrev(jacrev(f)) and hessian(f) are not drop-in "
                f"interchangeable under an outer vmap."
            )
        g = torch.einsum("boi,boj->bij", J, J)
        eye_d = torch.eye(latent_dim, dtype=g.dtype, device=g.device).expand(VMAP_CHUNK, latent_dim, latent_dim)
        g_inv = torch.linalg.solve(g, eye_d)

        raw = torch.einsum("bjk,bojk->bo", g_inv, Hess)
        alpha = torch.linalg.solve(g, torch.einsum("boi,bo->bi", J, raw).unsqueeze(-1)).squeeze(-1)

        H_parts.append((raw - torch.einsum("boi,bi->bo", J, alpha))[:n_real].detach())
        cond_parts.append(torch.linalg.cond(g)[:n_real].detach())

    H_vec = torch.cat(H_parts, dim=0)
    metric_cond = torch.cat(cond_parts, dim=0)

    return {
        "H_vec": H_vec,
        "H_norm": torch.linalg.norm(H_vec, dim=-1),
        "metric_condition_number": metric_cond,
        "jacobian_shape": jacobian_shape,
        "hessian_shape": hessian_shape,
        "activation": activation,
        "curvature_convention": CURVATURE_CONVENTION,
    }


def decoder_geometry(curvature_model: Decodes, z: torch.Tensor, forward_mode: bool = False) -> Dict[str, np.ndarray]:
    """J (b,D,d), Hess (b,D,d,d), image (b,D) of the sphere-projected decoder at latent codes z,
    by torch.func in the sealed VMAP_CHUNK width; then g, ginv, II = Hess - J Gamma, H = tr_g II.

    forward_mode=False is the original reverse-mode path (jacrev, hessian). forward_mode=True takes both
    derivatives forward (jacfwd, jacfwd(jacfwd)): with d << D the intermediates are O(b d^2 D), never
    O(b D^2), so a D = 4096 decoder fits on a GPU. Same quantities; rounding differs from reverse mode."""
    decode_one = plain_decoder_map(curvature_model)
    if forward_mode:
        jac_fn, hess_fn = jacfwd(decode_one), jacfwd(jacfwd(decode_one))
    else:
        jac_fn, hess_fn = jacrev(decode_one), hessian(decode_one)
    Js: List[np.ndarray] = []
    Hs: List[np.ndarray] = []
    for start in range(0, z.shape[0], VMAP_CHUNK):
        real = z[start : start + VMAP_CHUNK]
        chunk = _pad_to_chunk(real)
        J = vmap(jac_fn)(chunk)[: real.shape[0]]
        Hc = vmap(hess_fn)(chunk)[: real.shape[0]]
        Js.append(J.detach().cpu().numpy())
        Hs.append(Hc.detach().cpu().numpy())
    J = np.concatenate(Js)
    Hess = np.concatenate(Hs)
    with torch.no_grad():
        image = curvature_model.decode(z).detach().cpu().numpy()
    g = np.einsum("bai,baj->bij", J, J)
    ginv = np.linalg.inv(g)
    Gamma = np.einsum("bkl,bal,baij->bkij", ginv, J, Hess)
    II = Hess - np.einsum("bak,bkij->baij", J, Gamma)
    H = np.einsum("bij,baij->ba", ginv, II)
    return {"J": J, "Hess": Hess, "image": image, "g": g, "ginv": ginv, "II": II, "H": H, "cond_g": np.linalg.cond(g)}


def geometry_forward_mode(device: str) -> bool:
    """CPU keeps the original reverse-mode geometry; a GPU run takes it in forward mode (fits at D = 4096)."""
    return device != "cpu"


def scored_geometry(geo: Dict[str, np.ndarray], device: str) -> Dict[str, np.ndarray]:
    """On a GPU run, score from the float32 arrays the run saves, so the saved npz and the record agree
    exactly (a later reader of the npz reproduces the partials bit for bit). CPU is unchanged."""
    if device == "cpu":
        return geo
    return geometry_from_arrays(
        geo["J"].astype(np.float32), geo["Hess"].astype(np.float32), geo["image"].astype(np.float32)
    )


def geometry_from_arrays(J: np.ndarray, Hess: np.ndarray, image: np.ndarray) -> Dict[str, np.ndarray]:
    """Same algebra as ``ppf.decoder_geometry``, from stored arrays."""
    J = J.astype(np.float64)
    Hess = Hess.astype(np.float64)
    image = image.astype(np.float64)
    g = np.einsum("bai,baj->bij", J, J)
    ginv = np.linalg.inv(g)
    Gamma = np.einsum("bkl,bal,baij->bkij", ginv, J, Hess)
    II = Hess - np.einsum("bak,bkij->baij", J, Gamma)
    H = np.einsum("bij,baij->ba", ginv, II)
    return {"J": J, "Hess": Hess, "image": image, "g": g, "ginv": ginv, "II": II, "H": H}
