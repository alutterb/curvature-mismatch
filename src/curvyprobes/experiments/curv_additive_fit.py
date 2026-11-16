"""Numerics of the held-out additive curvature test (curv_additive.py): one anchor's features and centred Gram
matrices, the fold fits and the two kinds of label with nothing to find.

readout(x) = b + x.w + gamma q(x), q = (1/2) <w_S, II^S>(u, u) in an anchor's chart, everything fitted on four folds
and scored on the fifth. Per anchor and fold the centred cross products of [residual, features] over the training rows
and over the test rows are all any least-squares add-on needs (curv_additive_analyse.py).

Brought in from the cp-curv-additive pod run (2026-11-11) with its numbers unchanged: the code that ran is the code
here, with type annotations and the thread setting moved to `threadpoolctl.threadpool_limits` in curv_additive.main
(the CLI registers the command with policy NONE, so torch is never imported).
"""

from typing import Any, Dict, List, Sequence, Tuple, cast

import numpy as np
from scipy.stats import ortho_group
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from curvyprobes.experiments.normal_scaling_controls import in_sphere, matched, rotate_tangent, split_weight
from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.ii_spectrum import sym_flatten


FEATURES = (
    "curv",  # (1/2) <w_S, II^S>(u,u): the primary feature
    "curv_full",  # (1/2) <w_N, II>(u,u): adds the sphere term
    "rand_normal",  # control (a): w_S replaced by a random in-sphere normal direction of equal norm
    "rot_tangent",  # control (b): <w_S, II^S> conjugated by a Haar rotation of the chart (same spectrum)
    "shuffle",  # control (b'): w_S contracted with II^S of a non-overlapping anchor
    "generic",  # control (c): (1/2) u^T G u, G a GOE matrix in a g-orthonormal frame
    "iso",  # control (c'): (1/2) |u|_g^2
    "lin_S",  # control (e): the data-side normal readout x.w_S (linear in x)
    "undo_lit",  # filter undone, c_k = sigma_k^2 / (sigma_k^2 + 2 lambda / s^4)
    "undo_glob",  # filter undone, c_k = n_k^T F n_k, F the embedding's ridge filter on the fold's training rows
)
MATCHED = ("rand_normal", "rot_tangent", "shuffle", "generic", "iso")  # rescaled to curv's centred amplitude
N_BLOCKS = 32
KEYS = ("GT", "GS", "GTo", "GSo", "Go_all", "nT", "nS", "sstT", "sse_raw", "ceil", "sst", "n")
STREAM_DRAWS, STREAM_PARTNER, STREAM_SYN, STREAM_NULL = 11, 12, 13, 14


def geometry_from_arrays(J: np.ndarray, Hess: np.ndarray, image: np.ndarray) -> Dict[str, np.ndarray]:
    """curvyprobes.geometry.decoder.geometry_from_arrays, copied: that module imports torch at the top, and loading
    torch's shared objects from the pod's Ceph-backed venv is heavy I/O this numpy-only run does not need. A unit test
    asserts the two return identical arrays."""
    J = J.astype(np.float64)
    Hess = Hess.astype(np.float64)
    image = image.astype(np.float64)
    g = np.einsum("bai,baj->bij", J, J)
    ginv = np.linalg.inv(g)
    Gamma = np.einsum("bkl,bal,baij->bkij", ginv, J, Hess)
    II = Hess - np.einsum("bak,bkij->baij", J, Gamma)
    H = np.einsum("bij,baij->ba", ginv, II)
    return {"J": J, "Hess": Hess, "image": image, "g": g, "ginv": ginv, "II": II, "H": H}


def quad_forms(u: np.ndarray, A: np.ndarray) -> np.ndarray:
    """(1/2) u^T A_f u for a stack of forms A (F, d, d): (F, n)."""
    return cast(np.ndarray, 0.5 * ((u[None, :, :] @ A) * u[None, :, :]).sum(axis=2))


def contract(T: np.ndarray, W: np.ndarray) -> np.ndarray:
    """<w_f, T> for a stack of weights W (F, D) and a tensor T (D, d, d): (F, d, d). BLAS, not einsum."""
    return cast(np.ndarray, (W @ T.reshape(T.shape[0], -1)).reshape(W.shape[0], T.shape[1], T.shape[2]))


def control_draws(
    D: int, d: int, J: np.ndarray, ginv: np.ndarray, xhat: np.ndarray, g: np.ndarray, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """The label-free random objects of one anchor, fixed across folds, labels and penalties."""
    r = rng.standard_normal(size=(D,))
    r = r - J @ (ginv @ (J.T @ r))
    r = r - float(r @ xhat) * xhat
    r = r / np.linalg.norm(r)
    Q = ortho_group.rvs(d, random_state=rng)
    G = rng.standard_normal((d, d))
    G = (G + G.T) / np.sqrt(2.0)
    L = np.linalg.cholesky(g)
    return {"r_dir": r, "Q": Q, "A_generic": L @ G @ L.T}


def anchor_features(
    Xn: np.ndarray,
    x0: np.ndarray,
    W: np.ndarray,
    alphas: np.ndarray,
    n_train: np.ndarray,
    J: np.ndarray,
    g: np.ndarray,
    ginv: np.ndarray,
    II: np.ndarray,
    xhat: np.ndarray,
    II_S_other: np.ndarray,
    draws: Dict[str, np.ndarray],
    eig: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """The feature columns at one anchor for each fold weight: (F, n, len(FEATURES)), and label-free diagnostics.

    W (F, D) fold weights; alphas, n_train (F,) their penalties and training-row counts; eig = (lam (F, D), V (F, D, D))
    the eigen-decomposition of each fold's centred training Gram matrix (for undo_glob)."""
    F = W.shape[0]
    u = (Xn - x0[None, :]) @ J @ ginv  # chart coordinates, as scaling_at_anchor
    II_S = in_sphere(II, xhat)
    WT, _, WS = split_weight(W, J, ginv, xhat)
    WN = W - WT
    A_S = contract(II_S, WS)
    q = {"curv": quad_forms(u, A_S), "curv_full": quad_forms(u, contract(II, WN))}
    wS_norm = np.linalg.norm(WS, axis=1)
    q["rand_normal"] = quad_forms(u, contract(II_S, draws["r_dir"][None, :]) * wS_norm[:, None, None])
    q["rot_tangent"] = quad_forms(u, np.stack([rotate_tangent(A_S[f], g, draws["Q"]) for f in range(F)]))
    q["shuffle"] = quad_forms(u, contract(II_S_other, WS))
    q["generic"] = np.repeat(quad_forms(u, draws["A_generic"][None]), F, axis=0)
    q["iso"] = np.repeat(quad_forms(u, g[None]), F, axis=0)
    q["lin_S"] = (Xn @ WS.T).T
    # singular patterns of II^S in orthonormal chart coordinates: flattened II^S = U diag(sigma) Vt
    _, R = np.linalg.qr(J)
    Rinv = np.linalg.inv(R)
    U, sigma, _ = np.linalg.svd(sym_flatten(Rinv.T[None] @ II_S @ Rinv[None]), full_matrices=False)
    s2 = float((u @ R.T).var(axis=0).mean())  # variance of an orthonormal chart coordinate over the patch
    coef = WS @ U  # (F, m): n_k . w_S
    lam = np.asarray(alphas, float) / np.asarray(n_train, float)
    c_lit = sigma[None, :] ** 2 / (sigma[None, :] ** 2 + 2.0 * lam[:, None] / s2**2)
    c_glob = np.stack(
        [((U.T @ eig[1][f]) ** 2) @ (eig[0][f] / (eig[0][f] + alphas[f])) for f in range(F)]
    )  # n_k^T F n_k
    for name, c in (("undo_lit", c_lit), ("undo_glob", c_glob)):
        undone = np.divide(coef, c, out=np.zeros_like(coef), where=c > 1e-12)  # kappa_k / c_k; a dead pattern stays 0
        q[name] = quad_forms(u, contract(II_S, undone @ U.T))
    for name in MATCHED:
        q[name] = np.stack([matched(q[name][f], q["curv"][f]) for f in range(F)])
    feats = np.stack([q[name] for name in FEATURES], axis=2)
    diag = {
        "s2": s2,
        "sigma_max": float(sigma[0]),
        "sigma_min": float(sigma[-1]),
        "wS_norm": float(wS_norm.mean()),
        "c_lit_strong_weak": [float(c_lit[:, :8].mean()), float(c_lit[:, -34:].mean())],
        "c_glob_strong_weak": [float(c_glob[:, :8].mean()), float(c_glob[:, -34:].mean())],
    }
    return feats, u @ R.T, diag


def centred_grams(Z: np.ndarray, train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cross products of the columns of Z over the training rows and over the test rows, both centred with the
    TRAINING means (a model with an intercept fitted on the training rows sees exactly these)."""
    mu = Z[train].mean(axis=0)
    Zt, Zs = Z[train] - mu, Z[test] - mu
    return Zt.T @ Zt, Zs.T @ Zs


def anchor_stats(
    Xn: np.ndarray,
    yn: np.ndarray,
    fold: np.ndarray,
    x0: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    alphas: np.ndarray,
    n_train: np.ndarray,
    J: np.ndarray,
    g: np.ndarray,
    ginv: np.ndarray,
    II: np.ndarray,
    xhat: np.ndarray,
    II_S_other: np.ndarray,
    draws: Dict[str, np.ndarray],
    eig: Tuple[np.ndarray, np.ndarray],
    ceilings: bool = True,
) -> Dict[str, Any]:
    """Everything the analysis needs from one anchor. Rows: the patch's finite-label rows; fold[k] the fold that held
    row k out. Nested design (primary): for test fold f, residual and features of every row come from w_f. All-out-of-
    fold design (sensitivity): every row's residual and feature come from the fold fit that excluded it."""
    F, n = W.shape[0], Xn.shape[0]
    feats, u_on, diag = anchor_features(Xn, x0, W, alphas, n_train, J, g, ginv, II, xhat, II_S_other, draws, eig)
    E = yn[None, :] - (Xn @ W.T).T - b[:, None]  # (F, n): residual under each fold weight
    p = 1 + len(FEATURES)
    out: Dict[str, Any] = {k: np.zeros((F, p, p)) for k in ("GT", "GS", "GTo", "GSo")}
    out.update(nT=np.zeros(F), nS=np.zeros(F), sstT=np.zeros(F), sse_raw=np.zeros(F), ceil=np.full((F, 6), np.nan))
    rows = np.arange(n)
    Zo = np.column_stack([E[fold, rows], feats[fold, rows]])  # all-out-of-fold vectors
    A = quad_design((u_on - u_on.mean(axis=0)) / u_on.std(axis=0))
    d = u_on.shape[1]
    for f in range(F):
        test = fold == f
        train = ~test
        Z = np.column_stack([E[f], feats[f]])
        out["GT"][f], out["GS"][f] = centred_grams(Z, train, test)
        out["GTo"][f], out["GSo"][f] = centred_grams(Zo, train, test)
        out["nT"][f], out["nS"][f] = train.sum(), test.sum()
        out["sstT"][f] = float(((yn[train] - yn[train].mean()) ** 2).sum())
        out["sse_raw"][f] = float((E[f][test] ** 2).sum())  # the out-of-fold probe as fitted, no patch intercept
        if ceilings and train.sum() > A.shape[1] + 8:
            e_bar = E[f][train].mean()
            r = E[f][test] - e_bar
            for j, cols in enumerate((slice(0, 1 + d), slice(None))):  # loc_lin, loc_quad
                coef, *_ = np.linalg.lstsq(A[train][:, cols], E[f][train], rcond=None)
                pred = A[test][:, cols] @ coef - e_bar
                out["ceil"][f, 3 * j : 3 * j + 3] = [
                    float(((r - pred) ** 2).sum()),
                    float(r @ pred),
                    float(pred @ pred),
                ]
    Zc = Zo - Zo.mean(axis=0)
    out["Go_all"] = Zc.T @ Zc  # all rows, own centring: ties this run to the committed oof:S / oof:S_model arrays
    out["sst"] = float(((yn - yn.mean()) ** 2).sum())
    out["n"] = float(n)
    out["diag"] = diag
    return out


def fold_fits(
    X: np.ndarray, y: np.ndarray, alphas: Sequence[float], n_folds: int, fold_seed: int, want_eig: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Ridge fits on the finite rows with each fold held out, fold f at alphas[f] (the fold structure of
    normal_scaling_controls.fold_fits and of the published out-of-fold probe). Also each fold's training-row count and
    the eigen-decomposition of its centred training Gram matrix."""
    fin = np.flatnonzero(np.isfinite(y))
    D = X.shape[1]
    W, b, fold = np.zeros((n_folds, D)), np.zeros(n_folds), np.full(y.shape[0], -1)
    n_train = np.zeros(n_folds)
    lam, V = np.zeros((n_folds, D)), np.zeros((n_folds, D, D))
    for f, (train, test) in enumerate(KFold(n_splits=n_folds, shuffle=True, random_state=fold_seed).split(fin)):
        Xt = X[fin[train]]
        ridge = Ridge(alpha=float(alphas[f])).fit(Xt, y[fin[train]])
        W[f], b[f], fold[fin[test]] = ridge.coef_, ridge.intercept_, f
        n_train[f] = train.size
        if want_eig:
            Xc = Xt - Xt.mean(axis=0)
            lam[f], V[f] = np.linalg.eigh(Xc.T @ Xc)
    return W, b, fold, n_train, (np.maximum(lam, 0.0), V)


def oof_r2(X: np.ndarray, y: np.ndarray, W: np.ndarray, b: np.ndarray, fold: np.ndarray) -> float:
    fin = fold >= 0
    pred = np.einsum("ka,ka->k", X[fin], W[fold[fin]]) + b[fold[fin]]
    return float(1.0 - ((y[fin] - pred) ** 2).sum() / ((y[fin] - y[fin].mean()) ** 2).sum())


def synthetic_linear(X: np.ndarray, rho: float, seed: List[int]) -> np.ndarray:
    """y = X beta + noise with isotropic beta and population R^2 rho: a label with nothing a linear readout misses."""
    rng = np.random.default_rng(seed)
    signal = (X - X.mean(axis=0)) @ rng.standard_normal(X.shape[1])
    signal /= signal.std()
    return cast(np.ndarray, signal + np.sqrt((1.0 - rho) / rho) * rng.standard_normal(X.shape[0]))


def linear_null_twin(X: np.ndarray, y: np.ndarray, alpha: float, seed: List[int]) -> np.ndarray:
    """The label's own fitted linear part plus its residuals in a random order: the same signal spectrum and the same
    residual distribution, and nothing a linear readout cannot reach. Non-finite rows stay non-finite."""
    fin = np.isfinite(y)
    ridge = Ridge(alpha=float(alpha)).fit(X[fin], y[fin])
    fitted = ridge.predict(X[fin])
    twin = np.full(y.shape[0], np.nan)
    twin[fin] = fitted + np.random.default_rng(seed).permutation(y[fin] - fitted)
    return twin
