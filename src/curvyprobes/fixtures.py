"""Synthetic fixtures (spec 5.4 fixtures.py): the in-sphere generator of the adjudication runner with its latent draw
and batched decode, the FIXTURE and SMOKE configurations, the smoke dataset of the probe-facing runner, and the labels
and label derivatives of the fixture and tensor-fidelity runners. [torch]"""

from typing import Any, Callable, Dict, Protocol, Sequence, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch.func import hessian, jacrev, vmap

from curvyprobes.config import prereg_stats
from curvyprobes.config.tensor_fidelity import BUMP_WIDTH, LABEL_SEED, LAMBDAS, label_name


# The fixture.
FIXTURE: Dict[str, Any] = {
    "d": 16, "D": 768, "n": 86471, "a": 0.8,
    "bump_widths": (0.7, 0.9, 0.8, 1.0), "bump_amps": (1.0, -0.8, 0.6, -0.5),
    "scale_choices": (0.4, 0.6, 0.9), "scale_probs": (0.2, 0.5, 0.3),
    "k": prereg_stats.K_NEIGHBOURS, "n_anchors": prereg_stats.N_ANCHORS,
}
SMOKE: Dict[str, Any] = {**FIXTURE, "d": 4, "D": 64, "n": 4000, "k": 128, "n_anchors": 64}
SMOKE_EPOCHS = 3

_LabelFn = Callable[[torch.Tensor], torch.Tensor]


def _unit(v: Any) -> np.ndarray:
    return cast(np.ndarray, v / np.linalg.norm(v))


def _tensor(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float64)


def stereo(z: torch.Tensor) -> torch.Tensor:
    """Inverse stereographic projection onto S^d (d+1 coordinates)."""
    s = (z * z).sum(-1, keepdim=True)
    return torch.cat([2 * z, s - 1], dim=-1) / (1 + s)


class InSphereGenerator(torch.nn.Module):
    """G(z) = normalize([stereo(z); a * bumps(z); 0...]) @ Q^T, float64, image in S^(D-1).

    Has no parameters and no activation modules, so `assert_c2_decoder` reports `no-activation-modules` and the
    float64 guard passes on the buffers' dtype.
    """

    Q: torch.Tensor
    centres: torch.Tensor
    widths: torch.Tensor
    amps: torch.Tensor

    def __init__(self, d: int, D: int, a: float, widths: Sequence[float], amps: Sequence[float], seed: int) -> None:
        super().__init__()
        if D < d + 2:
            raise ValueError(f"D={D} must be at least d+2={d + 2}")
        self.d, self.D, self.a = d, D, a
        gen = torch.Generator().manual_seed(seed)
        Q = torch.linalg.qr(torch.randn(D, D, generator=gen, dtype=torch.float64))[0]
        # one randn call per bump centre (one (n_bumps, d) call would draw differently)
        centres = torch.stack([torch.randn(d, generator=gen, dtype=torch.float64) * 0.5 for _ in widths])
        self.register_buffer("Q", Q)
        self.register_buffer("centres", centres)
        self.register_buffer("widths", torch.tensor(widths, dtype=torch.float64))
        self.register_buffer("amps", torch.tensor(amps, dtype=torch.float64))

    def bumps(self, z: torch.Tensor) -> torch.Tensor:
        """(b, 1) sum of the Gaussian bumps."""
        sq = ((z[:, None, :] - self.centres[None, :, :]) ** 2).sum(-1)
        return (torch.exp(-sq / (2 * self.widths**2)) * self.amps).sum(-1, keepdim=True)

    def raw(self, z: torch.Tensor) -> torch.Tensor:
        """(b, D), before normalising."""
        padding = torch.zeros(z.shape[0], self.D - self.d - 2, dtype=z.dtype)
        return torch.cat([stereo(z), self.a * self.bumps(z), padding], -1) @ self.Q.T

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        F = self.raw(z)
        return cast(torch.Tensor, F / F.norm(dim=-1, keepdim=True))


def draw_latents(n: int, d: int, scale_choices: Sequence[float], scale_probs: Sequence[float], seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    s = rng.choice(np.asarray(scale_choices, float), size=n, p=np.asarray(scale_probs, float))
    return cast(NDArray[np.float64], rng.standard_normal((n, d)) * s[:, None])


def generate_points(G: InSphereGenerator, z: np.ndarray, batch: int = 8192) -> np.ndarray:
    X = np.empty((z.shape[0], G.D), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, z.shape[0], batch):
            X[start:start + batch] = G.decode(_tensor(z[start:start + batch])).numpy()
    return X


class _HasSeed(Protocol):
    @property
    def seed(self) -> int: ...


def load_smoke(args: _HasSeed) -> Dict[str, Any]:
    """The smoke dataset of the probe-facing runner; args is anything with an int seed."""
    cfg = SMOKE
    G = InSphereGenerator(cfg["d"], cfg["D"], cfg["a"], cfg["bump_widths"], cfg["bump_amps"], seed=args.seed)
    z = draw_latents(cfg["n"], cfg["d"], cfg["scale_choices"], cfg["scale_probs"], seed=args.seed + 1)
    X = generate_points(G, z)
    n, d = cfg["n"], cfg["d"]
    rng = np.random.default_rng(args.seed + 7)
    y1 = z @ _unit(rng.standard_normal(d))
    y2 = np.sin(2 * y1) + (z @ rng.standard_normal(d)) ** 2
    y2[rng.random(n) < 0.05] = np.nan  # exercise the finite-row path
    return {"X": X, "labels": {"lin": y1, "nonlin_with_nan": y2}, "in_dim": cfg["D"], "smoke_cfg": cfg}


def weighted_subsample(H_pool: np.ndarray, gamma: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices into the pool: n draws without replacement with p ∝ ||H_tan||^gamma, ||H_tan|| clipped to its [p05, p95]
    band so a near-zero curvature cannot dominate the weights."""
    lo, hi = np.percentile(H_pool, [5, 95])
    w = np.clip(H_pool, lo, hi) ** gamma
    return np.sort(rng.choice(H_pool.shape[0], size=n, replace=False, p=w / w.sum()))


def make_decodability_labels(z: np.ndarray, X: np.ndarray, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    a1 = _unit(rng.standard_normal(z.shape[1]))
    a2 = _unit(rng.standard_normal(z.shape[1]))
    w = _unit(rng.standard_normal(X.shape[1]))
    u1, u2 = z @ a1, z @ a2
    return {"ambient_linear_null": X @ w, "intrinsic_linear": u1, "nonlinear": np.sin(2.0 * u1) + u2**2 - 0.5 * u1 * u2}


def label_derivatives(name: str, z: np.ndarray, x_rot: np.ndarray, geo: Dict[str, np.ndarray], Qt18: np.ndarray, a1: np.ndarray, a2: np.ndarray, w_true: np.ndarray) -> Dict[str, np.ndarray]:
    """Chart-coordinate gradient (b, d) and Hessian (b, d, d) of each label at the anchors (x_rot unused)."""
    b, d = z.shape
    if name == "intrinsic_linear":
        return {"grad": np.tile(a1, (b, 1)), "hess": np.zeros((b, d, d))}
    if name == "nonlinear":
        u1, u2 = z @ a1, z @ a2
        grad = (2 * np.cos(2 * u1))[:, None] * a1 + (2 * u2)[:, None] * a2 - 0.5 * (u2[:, None] * a1 + u1[:, None] * a2)
        hess = (-4 * np.sin(2 * u1))[:, None, None] * np.outer(a1, a1)[None] + 2 * np.outer(a2, a2)[None] - 0.5 * (np.outer(a1, a2) + np.outer(a2, a1))[None]
        return {"grad": grad, "hess": hess}
    if name == "ambient_linear_null":
        c18 = Qt18 @ w_true  # w_true in the unrotated frame
        grad = np.einsum("bai,a->bi", geo["J"], c18)
        hess = np.einsum("baij,a->bij", geo["Hs"], c18)  # chart Hessian of c.x(z)
        return {"grad": grad, "hess": hess}
    raise ValueError(name)


BUMP_FLIP = np.array([1.0, -1.0, -1.0, 1.0])


def bumpalt(G: Any, z: np.ndarray, beta: float) -> Dict[str, np.ndarray]:
    """Alignment-demo label piece beta*h_alt(z): the generator's Gaussian bumps with two amplitude signs flipped, so the
    label's Hessian matches the surface's in-sphere bending near two bumps and opposes it near the other two. Not
    linearly readable from the ambient coordinates. Analytic chart derivatives."""
    c = G.centres.numpy()
    w = G.widths.numpy()
    A = G.amps.numpy() * BUMP_FLIP[: len(w)]
    diff = z[:, None, :] - c[None, :, :]
    e = np.exp(-(diff**2).sum(-1) / (2 * w**2)) * A
    val = beta * e.sum(-1)
    grad = beta * np.einsum("bm,bmi->bi", e, -diff / (w**2)[None, :, None])
    hess = beta * (np.einsum("bm,bmi,bmj->bij", e / (w**4)[None, :], diff, diff) - np.einsum("bm,ij->bij", e / (w**2)[None, :], np.eye(z.shape[1])))
    return {"val": val, "grad": grad, "hess": hess}


def _batched(f: _LabelFn, zt: torch.Tensor, batch: int = 8192) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([f(zt[s:s + batch]).numpy() for s in range(0, zt.shape[0], batch)])


def make_tf_labels(G: InSphereGenerator, z_all: np.ndarray) -> Dict[str, Any]:
    """lin, nonlin (the smoke fixture's shapes) and y_lambda = <w0, G(z)>/s_a + lambda * h(z)/s_h."""
    rng = np.random.default_rng(LABEL_SEED)
    a1 = _tensor(_unit(rng.standard_normal(G.d)))
    a2 = _tensor(rng.standard_normal(G.d))
    w0_np = _unit(rng.standard_normal(G.D))
    w0 = _tensor(w0_np)
    centres = _tensor(rng.standard_normal((2, G.d)) * 0.5)

    lin: _LabelFn = lambda z: z @ a1
    nonlin: _LabelFn = lambda z: torch.sin(2 * (z @ a1)) + (z @ a2) ** 2
    ambient: _LabelFn = lambda z: G.decode(z) @ w0
    bump: _LabelFn = lambda z: torch.exp(-((z[:, None, :] - centres[None, :, :]) ** 2).sum(-1) / (2 * BUMP_WIDTH**2)).sum(-1)

    zt = _tensor(z_all)
    s_a = float(np.std(_batched(ambient, zt)))
    s_h = float(np.std(_batched(bump, zt)))

    def y_lambda(lam: float) -> _LabelFn:
        return lambda z: ambient(z) / s_a + lam * bump(z) / s_h

    f: Dict[str, _LabelFn] = {"lin": lin, "nonlin": nonlin}
    for lam in LAMBDAS:
        f[label_name(lam)] = y_lambda(lam)
    y = {name: _batched(fn, zt) for name, fn in f.items()}
    return {"f": f, "y": y, "w0": w0_np, "scales": {"ambient": s_a, "bump": s_h}}


def covariant_hessian(f: _LabelFn, geo: Dict[str, np.ndarray], z_anchor: np.ndarray) -> np.ndarray:
    """nabla^2 f = d^2 f - Gamma^k d_k f, Gamma^k_ij = ginv^{kl} J_l . d_i d_j G (float64 autodiff)."""
    zt = _tensor(z_anchor)

    def f_one(z1: torch.Tensor) -> torch.Tensor:
        return f(z1.unsqueeze(0)).squeeze(0)

    grad = vmap(jacrev(f_one))(zt).detach().numpy()
    hess = vmap(hessian(f_one))(zt).detach().numpy()
    Gamma = np.einsum("bkl,bal,baij->bkij", geo["ginv"], geo["J"], geo["Hess"])
    return cast(np.ndarray, hess - np.einsum("bkij,bk->bij", Gamma, grad))
