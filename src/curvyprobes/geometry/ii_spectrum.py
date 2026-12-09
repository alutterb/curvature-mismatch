"""Spectrum of the second fundamental form per anchor, numpy only (spec 5.4 geometry/ii_spectrum.py): the computation of
runners/12_ii_rank_run.py with its decision rule; the command (thread policy II_RANK) is experiments/ii_rank.py.
"""

from pathlib import Path
from typing import Any

import numpy as np


FULL_FRAC = 0.9  # k99 >= FULL_FRAC * m  -> "full"
LOW_FRAC = 0.25  # k90 <= LOW_FRAC * m   -> "low"
CHUNK = 32


def sym_weights(d: int) -> np.ndarray:
    """(m,) weights of the upper triangle in triu order: 1 on the diagonal, sqrt 2 off it."""
    iu, ju = np.triu_indices(d)
    return np.where(iu == ju, 1.0, np.sqrt(2.0))


def sym_flatten(T: np.ndarray) -> np.ndarray:
    """(..., d, d) symmetric -> (..., m), off-diagonals times sqrt 2 (Frobenius-preserving)."""
    d = T.shape[-1]
    iu, ju = np.triu_indices(d)
    return np.asarray(T[..., iu, ju] * sym_weights(d))


def _ii_on(J: np.ndarray, Hess: np.ndarray) -> dict[str, np.ndarray]:
    """J = QR and the second fundamental form in the orthonormal coordinates u = R z."""
    J = J.astype(np.float64)
    Hess = Hess.astype(np.float64)
    g = np.einsum("bai,baj->bij", J, J)
    ginv = np.linalg.inv(g)
    JtH = np.einsum("bai,bajk->bijk", J, Hess)
    II = Hess - np.einsum("bai,bij,bjkl->bakl", J, ginv, JtH)
    Q, R = np.linalg.qr(J)
    Rinv = np.linalg.inv(R)
    II_on = np.einsum("baij,bip,bjq->bapq", II, Rinv, Rinv)
    return {"Q": Q, "R": R, "II_on": II_on}


def _unit_and_radial(II_on: np.ndarray, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    img = image.astype(np.float64)
    xh = img / np.linalg.norm(img, axis=1, keepdims=True)
    rad = np.einsum("ba,bapq->bpq", xh, II_on)
    return xh, rad


def in_sphere(II_on: np.ndarray, image: np.ndarray) -> np.ndarray:
    """II with its component along each anchor's unit image removed: the form of the sheet inside the unit sphere."""
    xh, rad = _unit_and_radial(II_on, image)
    return np.asarray(II_on - xh[:, :, None, None] * rad[:, None])


def spectrum_metrics(s: np.ndarray) -> dict[str, Any]:
    """Effective rank, participation ratio, k90, k99 and condition number of a singular-value spectrum."""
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
    """Singular values of the in-sphere and the full II per anchor, and the deviation of the radial part from -I."""
    II_on = _ii_on(J, Hess)["II_on"]
    d = II_on.shape[-1]
    _, radial = _unit_and_radial(II_on, image)
    radial_dev = np.abs(radial + np.eye(d)[None]).max(axis=(1, 2))
    II_S = in_sphere(II_on, image)
    s_in = np.linalg.svd(sym_flatten(II_S), compute_uv=False)
    s_full = np.linalg.svd(sym_flatten(II_on), compute_uv=False)
    return {"s_insphere": s_in, "s_full": s_full, "radial_dev": radial_dev}


def random_reference(D: int, m: int, seed: int = 0) -> dict[str, Any]:
    """Spectrum metrics of a Gaussian (D, m) matrix."""
    return spectrum_metrics(np.linalg.svd(np.random.default_rng(seed).standard_normal((D, m)), compute_uv=False))


def verdict(med_k90: float, med_k99: float, m: int) -> str:
    if med_k99 >= FULL_FRAC * m:
        return "full"
    if med_k90 <= LOW_FRAC * m:
        return "low"
    return "partial"


def _quartiles(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(x) for x in np.percentile(np.array([r[key] for r in rows], dtype=np.float64), [25, 50, 75])]


def run_encoder(npz_path: str | Path) -> tuple[dict[str, Any], np.ndarray]:
    """II spectrum summary of one stored encoder geometry (J, Hess, image), and the in-sphere spectra."""
    z = np.load(npz_path)
    J, Hess, image = z["J"], z["Hess"], z["image"]
    n, D, d = J.shape
    m = d * (d + 1) // 2
    chunks = [ii_spectra(J[a:a + CHUNK], Hess[a:a + CHUNK], image[a:a + CHUNK]) for a in range(0, n, CHUNK)]
    s_in = np.concatenate([c["s_insphere"] for c in chunks])
    s_full = np.concatenate([c["s_full"] for c in chunks])
    dev = np.concatenate([c["radial_dev"] for c in chunks])
    per = [spectrum_metrics(s) for s in s_in]
    per_full = [spectrum_metrics(s) for s in s_full]
    summ = {k: _quartiles(per, k) for k in ("erank", "pr", "k90", "k99", "cond")}
    summ_full = {k: _quartiles(per_full, k) for k in ("erank", "pr", "k90", "k99")}
    norm_spec = s_in / s_in[:, :1]
    summary = {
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
    }
    return summary, s_in
