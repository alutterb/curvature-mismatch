"""Synthetic fixtures (spec 5.4 fixtures.py): the in-sphere generator of the adjudication runner with its latent draw and
batched decode, the FIXTURE and SMOKE configurations, the smoke dataset of the probe-facing runner, and the labels and
label derivatives of the fixture and tensor-fidelity runners. [torch]; it sits at L3 because it imports geometry."""

import argparse
from typing import TYPE_CHECKING, Any, Dict, Sequence, cast

import numpy as np
import torch
from torch.func import hessian, jacrev, vmap

from curvyprobes.config import prereg_stats
from curvyprobes.config.tensor_fidelity import BUMP_WIDTH, LABEL_SEED, LAMBDAS, label_name


if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from curvyprobes.config.schema import NormalScalingConfig, ProbeFacingConfig, SplitRunConfig


# The fixture.
FIXTURE: Dict[str, Any] = {
    "d": 16,
    "D": 768,
    "n": 86471,
    "a": 0.8,
    "bump_widths": (0.7, 0.9, 0.8, 1.0),
    "bump_amps": (1.0, -0.8, 0.6, -0.5),
    "scale_choices": (0.4, 0.6, 0.9),
    "scale_probs": (0.2, 0.5, 0.3),
    "k": prereg_stats.K_NEIGHBOURS,
    "n_anchors": prereg_stats.N_ANCHORS,
}


SMOKE: Dict[str, Any] = {**FIXTURE, "d": 4, "D": 64, "n": 4000, "k": 128, "n_anchors": 64}


SMOKE_EPOCHS = 3


def stereo(z: torch.Tensor) -> torch.Tensor:
    s = (z * z).sum(-1, keepdim=True)
    return torch.cat([2 * z, s - 1], dim=-1) / (1 + s)


class InSphereGenerator(torch.nn.Module):
    """G(z) = normalize([stereo(z); a * bumps(z); 0...]) @ Q^T, float64, image in S^(D-1).
    Has no parameters and no activation modules, so ``assert_c2_decoder`` reports
    ``no-activation-modules`` and the float64 guard passes on the buffers' dtype."""

    Q: torch.Tensor
    centres: torch.Tensor
    widths: torch.Tensor
    amps: torch.Tensor

    def __init__(self, d: int, D: int, a: float, widths: Sequence[float], amps: Sequence[float], seed: int):
        super().__init__()
        if D < d + 2:
            raise ValueError(f"D={D} must be at least d+2={d + 2}")
        self.d, self.D, self.a = d, D, a
        gen = torch.Generator().manual_seed(seed)
        A = torch.randn(D, D, generator=gen, dtype=torch.float64)
        Q, _ = torch.linalg.qr(A)
        self.register_buffer("Q", Q)
        self.register_buffer(
            "centres", torch.stack([torch.randn(d, generator=gen, dtype=torch.float64) * 0.5 for _ in widths])
        )
        self.register_buffer("widths", torch.tensor(widths, dtype=torch.float64))
        self.register_buffer("amps", torch.tensor(amps, dtype=torch.float64))

    def bumps(self, z: torch.Tensor) -> torch.Tensor:
        sq = ((z[:, None, :] - self.centres[None, :, :]) ** 2).sum(-1)  # (b, n_bumps)
        return (torch.exp(-sq / (2 * self.widths**2)) * self.amps).sum(-1, keepdim=True)

    def raw(self, z: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        v = torch.cat([stereo(z), self.a * self.bumps(z), torch.zeros(b, self.D - self.d - 2, dtype=z.dtype)], -1)
        return v @ self.Q.T

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        F = self.raw(z)
        return cast(torch.Tensor, F / F.norm(dim=-1, keepdim=True))


def draw_latents(
    n: int, d: int, scale_choices: Sequence[float], scale_probs: Sequence[float], seed: int
) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    s: NDArray[np.float64] = rng.choice(np.asarray(scale_choices, float), size=n, p=np.asarray(scale_probs, float))
    return rng.standard_normal((n, d)) * s[:, None]


def generate_points(G: InSphereGenerator, z: np.ndarray, batch: int = 8192) -> np.ndarray:
    out = np.empty((z.shape[0], G.D), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, z.shape[0], batch):
            zb = torch.as_tensor(z[start : start + batch], dtype=torch.float64)
            out[start : start + batch] = G.decode(zb).numpy()
    return out


def load_smoke(
    args: argparse.Namespace | ProbeFacingConfig | SplitRunConfig | NormalScalingConfig,
) -> Dict[str, Any]:
    cfg = SMOKE
    G = InSphereGenerator(cfg["d"], cfg["D"], cfg["a"], cfg["bump_widths"], cfg["bump_amps"], seed=args.seed)
    z = draw_latents(cfg["n"], cfg["d"], cfg["scale_choices"], cfg["scale_probs"], seed=args.seed + 1)
    X = generate_points(G, z)
    rng = np.random.default_rng(args.seed + 7)
    a1 = rng.standard_normal(cfg["d"])
    a1 /= np.linalg.norm(a1)
    y1 = z @ a1
    y2 = np.sin(2 * y1) + (z @ rng.standard_normal(cfg["d"])) ** 2
    y2[rng.random(cfg["n"]) < 0.05] = np.nan  # exercise the finite-row path
    return {"X": X, "labels": {"lin": y1, "nonlin_with_nan": y2}, "in_dim": cfg["D"], "smoke_cfg": cfg}


def weighted_subsample(H_pool: np.ndarray, gamma: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices into the pool: n draws without replacement with p ∝ ||H_tan||^gamma, ||H_tan||
    clipped to its [p05, p95] band so a near-zero curvature cannot dominate the weights."""
    lo, hi = np.percentile(H_pool, [5, 95])
    w = np.clip(H_pool, lo, hi) ** gamma
    return np.sort(rng.choice(H_pool.shape[0], size=n, replace=False, p=w / w.sum()))


def make_decodability_labels(z: np.ndarray, X: np.ndarray, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    d, D = z.shape[1], X.shape[1]
    a1 = rng.standard_normal(d)
    a1 /= np.linalg.norm(a1)
    a2 = rng.standard_normal(d)
    a2 /= np.linalg.norm(a2)
    w = rng.standard_normal(D)
    w /= np.linalg.norm(w)
    u1, u2 = z @ a1, z @ a2
    return {
        "ambient_linear_null": X @ w,
        "intrinsic_linear": u1,
        "nonlinear": np.sin(2.0 * u1) + u2**2 - 0.5 * u1 * u2,
    }


def label_derivatives(
    name: str,
    z: np.ndarray,
    x_rot: np.ndarray,
    geo: Dict[str, np.ndarray],
    Qt18: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    w_true: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Chart-coordinate gradient (b,d) and Hessian (b,d,d) of each label at the anchors."""
    b, d = z.shape
    if name == "intrinsic_linear":
        return {"grad": np.tile(a1, (b, 1)), "hess": np.zeros((b, d, d))}
    if name == "nonlinear":
        u1, u2 = z @ a1, z @ a2
        grad = (2 * np.cos(2 * u1))[:, None] * a1 + (2 * u2)[:, None] * a2 - 0.5 * (u2[:, None] * a1 + u1[:, None] * a2)
        hess = (
            (-4 * np.sin(2 * u1))[:, None, None] * np.outer(a1, a1)[None]
            + 2 * np.outer(a2, a2)[None]
            - 0.5 * (np.outer(a1, a2) + np.outer(a2, a1))[None]
        )
        return {"grad": grad, "hess": np.broadcast_to(hess, (b, d, d)).copy() if hess.shape[0] == 1 else hess}
    if name == "ambient_linear_null":
        c18 = Qt18 @ w_true  # w_true in the unrotated frame
        grad = np.einsum("bai,a->bi", geo["J"], c18)
        hess = np.einsum("baij,a->bij", geo["Hs"], c18)  # chart Hessian of c.x(z)
        return {"grad": grad, "hess": hess}
    raise ValueError(name)


BUMP_FLIP = np.array([1.0, -1.0, -1.0, 1.0])


def bumpalt(G: Any, z: np.ndarray, beta: float) -> Dict[str, np.ndarray]:
    """Alignment-demo label piece beta*h_alt(z): the generator's Gaussian bumps with two amplitude signs
    flipped, so the label's Hessian matches the surface's in-sphere bending near two bumps and opposes it
    near the other two. Not linearly readable from the ambient coordinates. Analytic chart derivatives."""
    c = G.centres.numpy()
    w = G.widths.numpy()
    A = G.amps.numpy() * BUMP_FLIP[: len(w)]
    diff = z[:, None, :] - c[None, :, :]  # (b, m, d)
    e = np.exp(-(diff**2).sum(-1) / (2 * w**2)) * A  # (b, m)
    val = beta * e.sum(-1)
    grad = beta * np.einsum("bm,bmi->bi", e, -diff / (w**2)[None, :, None])
    hess = beta * (
        np.einsum("bm,bmi,bmj->bij", e / (w**4)[None, :], diff, diff)
        - np.einsum("bm,ij->bij", e / (w**2)[None, :], np.eye(z.shape[1]))
    )
    return {"val": val, "grad": grad, "hess": hess}


def _batched(f: Callable[[torch.Tensor], torch.Tensor], zt: torch.Tensor, batch: int = 8192) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([f(zt[s : s + batch]).numpy() for s in range(0, zt.shape[0], batch)])


def make_tf_labels(G: InSphereGenerator, z_all: np.ndarray) -> Dict[str, Any]:
    """lin, nonlin (the smoke fixture's shapes) and y_lambda = <w0, G(z)>/s_a + lambda * h(z)/s_h."""
    rng = np.random.default_rng(LABEL_SEED)
    d, D = G.d, G.D
    t: Callable[[NDArray[np.float64]], torch.Tensor] = lambda v: torch.as_tensor(v, dtype=torch.float64)  # noqa: E731
    a1 = rng.standard_normal(d)
    a1 /= np.linalg.norm(a1)
    a2 = rng.standard_normal(d)
    w0 = rng.standard_normal(D)
    w0 /= np.linalg.norm(w0)
    centres = rng.standard_normal((2, d)) * 0.5
    a1t, a2t, w0t, ct = t(a1), t(a2), t(w0), t(centres)

    def lin(z: torch.Tensor) -> torch.Tensor:
        return z @ a1t

    def nonlin(z: torch.Tensor) -> torch.Tensor:
        return torch.sin(2 * (z @ a1t)) + (z @ a2t) ** 2

    def ambient(z: torch.Tensor) -> torch.Tensor:
        return G.decode(z) @ w0t

    def bump(z: torch.Tensor) -> torch.Tensor:
        return torch.exp(-((z[:, None, :] - ct[None, :, :]) ** 2).sum(-1) / (2 * BUMP_WIDTH**2)).sum(-1)

    zt = t(z_all)
    s_a = float(np.std(_batched(ambient, zt)))
    s_h = float(np.std(_batched(bump, zt)))
    f: Dict[str, Any] = {"lin": lin, "nonlin": nonlin}
    for lam in LAMBDAS:
        f[label_name(lam)] = (lambda lam_: lambda z: ambient(z) / s_a + lam_ * bump(z) / s_h)(lam)
    y = {name: _batched(fn, zt) for name, fn in f.items()}
    return {"f": f, "y": y, "w0": w0, "scales": {"ambient": s_a, "bump": s_h}}


def covariant_hessian(
    f: Callable[[torch.Tensor], torch.Tensor], geo: Dict[str, np.ndarray], z_anchor: np.ndarray
) -> np.ndarray:
    """nabla^2 f = d^2 f - Gamma^k d_k f, Gamma^k_ij = ginv^{kl} J_l . d_i d_j G (float64 autodiff)."""
    zt = torch.as_tensor(z_anchor, dtype=torch.float64)
    f_one: Callable[[torch.Tensor], torch.Tensor] = lambda z1: f(z1.unsqueeze(0)).squeeze(0)  # noqa: E731
    grad = vmap(jacrev(f_one))(zt).detach().numpy()
    hess: NDArray[np.float64] = vmap(hessian(f_one))(zt).detach().numpy()
    Gamma = np.einsum("bkl,bal,baij->bkij", geo["ginv"], geo["J"], geo["Hess"])
    return cast("NDArray[np.float64]", hess - np.einsum("bkij,bk->bij", Gamma, grad))
