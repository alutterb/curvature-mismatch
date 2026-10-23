"""Spectrum of the second fundamental form per anchor, numpy only (spec 5.4 geometry/ii_spectrum.py): the computation of
runners/12_ii_rank_run.py with its decision rule; the command (thread policy II_RANK) is experiments/ii_rank.py."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from numpy.typing import NDArray


FULL_FRAC = 0.9  # k99 >= FULL_FRAC * m  -> "full"


LOW_FRAC = 0.25  # k90 <= LOW_FRAC * m   -> "low"


CHUNK = 32


def sym_flatten(T: np.ndarray) -> np.ndarray:
    """(..., d, d) symmetric -> (..., d(d+1)/2), off-diagonals times sqrt 2 (Frobenius-preserving)."""
    d = T.shape[-1]
    iu, ju = np.triu_indices(d)
    w = np.where(iu == ju, 1.0, np.sqrt(2.0))
    return T[..., iu, ju] * w


def spectrum_metrics(s: np.ndarray) -> dict[str, Any]:
    s = np.sort(np.asarray(s, dtype=np.float64))[::-1]
    e = s**2
    tot = e.sum()
    p = e / tot
    nz = p[p > 0]
    cum = np.cumsum(p)
    return {
        "erank": float(np.exp(-(nz * np.log(nz)).sum())),
        "pr": float(1.0 / (p**2).sum()),
        "k90": int(np.searchsorted(cum, 0.9 - 1e-12) + 1),
        "k99": int(np.searchsorted(cum, 0.99 - 1e-12) + 1),
        "cond": float(s[0] / s[-1]) if s[-1] > 0 else float("inf"),
    }


def ii_spectra(J: np.ndarray, Hess: np.ndarray, image: np.ndarray) -> dict[str, np.ndarray]:
    """Singular values of the in-sphere and full II per anchor; J (b,D,d), Hess (b,D,d,d), image (b,D)."""
    J = J.astype(np.float64)
    Hess = Hess.astype(np.float64)
    image = image.astype(np.float64)
    d = J.shape[-1]
    g = np.einsum("bai,baj->bij", J, J)
    ginv = np.linalg.inv(g)
    JtH = np.einsum("bai,bajk->bijk", J, Hess)
    II = Hess - np.einsum("bai,bij,bjkl->bakl", J, ginv, JtH)
    _, R = np.linalg.qr(J)  # J = Q R, orthonormal coords u = R z
    Rinv = np.linalg.inv(R)
    II_on = np.einsum("baij,bip,bjq->bapq", II, Rinv, Rinv)
    xh = image / np.linalg.norm(image, axis=1, keepdims=True)
    radial = np.einsum("ba,bapq->bpq", xh, II_on)
    radial_dev = np.abs(radial + np.eye(d)[None]).max(axis=(1, 2))
    II_S = II_on - xh[:, :, None, None] * radial[:, None]
    s_in = np.linalg.svd(sym_flatten(II_S), compute_uv=False)
    s_full = np.linalg.svd(sym_flatten(II_on), compute_uv=False)
    return {"s_insphere": s_in, "s_full": s_full, "radial_dev": radial_dev}


def random_reference(D: int, m: int, seed: int = 0) -> dict[str, Any]:
    s = np.linalg.svd(np.random.default_rng(seed).standard_normal((D, m)), compute_uv=False)
    return spectrum_metrics(s)


def verdict(med_k90: float, med_k99: float, m: int) -> str:
    if med_k99 >= FULL_FRAC * m:
        return "full"
    if med_k90 <= LOW_FRAC * m:
        return "low"
    return "partial"


def run_encoder(npz_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    z = np.load(npz_path)
    J, Hess, image = z["J"], z["Hess"], z["image"]
    n, D, d = J.shape
    m = d * (d + 1) // 2
    s_in: list[NDArray[Any]] | NDArray[Any]
    s_full: list[NDArray[Any]] | NDArray[Any]
    dev: list[NDArray[Any]] | NDArray[Any]
    s_in, s_full, dev = [], [], []
    for a in range(0, n, CHUNK):
        out = ii_spectra(J[a : a + CHUNK], Hess[a : a + CHUNK], image[a : a + CHUNK])
        s_in.append(out["s_insphere"])
        s_full.append(out["s_full"])
        dev.append(out["radial_dev"])
    s_in = np.concatenate(s_in)
    s_full = np.concatenate(s_full)
    dev = np.concatenate(dev)
    per = [spectrum_metrics(s) for s in s_in]
    per_full = [spectrum_metrics(s) for s in s_full]

    def q(rows: list[dict[str, Any]], key: str) -> list[float]:
        v = np.array([r[key] for r in rows], dtype=np.float64)
        return [float(x) for x in np.percentile(v, [25, 50, 75])]

    summ = {k: q(per, k) for k in ("erank", "pr", "k90", "k99", "cond")}
    summ_full = {k: q(per_full, k) for k in ("erank", "pr", "k90", "k99")}
    norm_spec = s_in / s_in[:, :1]
    return {
        "n_anchors": int(n),
        "D": int(D),
        "d": int(d),
        "m": int(m),
        "insphere_p25_p50_p75": summ,
        "full_p25_p50_p75": summ_full,
        "radial_dev_max": float(dev.max()),
        "radial_dev_median": float(np.median(dev)),
        "median_normalised_spectrum": [float(x) for x in np.median(norm_spec, axis=0)],
        "random_reference": random_reference(D, m),
        "verdict": verdict(summ["k90"][1], summ["k99"][1], m),
    }, s_in
