"""Controls for the normal-scaling intervention (normal-scaling --controls): does the decoder's geometry add anything
beyond the fit?

The intervention scores the anchor's neighbours by a shape-flat readout plus t q, q = (1/2) <w_S, II^S>(u,u) the
decoder's in-sphere second-order term contracted with the fitted probe's in-sphere normal weight (variant S_model of
normal_scaling.py). Two reviews of the paper found that its sign and t* pattern follow from the ridge normal equations
for the data-side readout X w_S, and that a random normal direction is not a control for geometry because a random
direction was never fitted. The rows here keep the fitted w_S and change one thing at a time:

  shuffle       w_S contracted with II^S of another anchor whose neighbourhood shares no point with this one. The
                chart coordinates are the decoder's latent coordinates, the same at every anchor, so the foreign form
                acts on the same u.
  rot_normal    II^S rotated by a Haar rotation R of the in-sphere normal space. <w_S, R II^S> = <R^T w_S, II^S> and
                R^T w_S is uniform on the sphere of radius |w_S| in that space, so this row is equal in law to the
                paper's random_qmatched control; it is drawn here as that vector, from its own stream.
  rot_tangent   <w_S, II^S> conjugated by a Haar rotation of the chart in a g-orthonormal frame: the same normal
                direction, the same principal curvatures and metric norm, the wrong tangent directions.
  placebo:*     fixed-weight placebo (no probe refit): the same four quadratics scored against the probe's own
                prediction X w in place of y. The label then enters only through w: e0 = X w_S, and
                t* = <X w_S, q>/|q|^2 is decoder fidelity to the fitted readout.
  oof:S, oof:S_model
                the data-side readout and the decoder quadratic with out-of-fold weights: each neighbour is scored
                with the ridge fit of the fold that excluded it (base, w_S and intercept all from that fit).

Every control quadratic is rescaled to S_model's centred amplitude |q_c| on the actual neighbours, so the rows differ
in <e0, q_c> only. Per row: help and hurt rates, median change in local R^2 at t = +1 and -1, median t*, the one-sided
sign tests on a maximal set of anchors with pairwise neighbourhood overlap at most 5% of k (the paper's rule), and, for
rows scored against y, the paired sign test of S_model's gain against the row's on those anchors.

Readings, fixed before the pod run (curvature-experiment/results/geom-control/README.md repeats them): the decoder
geometry is anchor-specific if S_model's gain beats shuffle's at a majority of the thinned anchors with a two-sided
paired sign test p < 0.05, in at least three of the five encoders per label and probe; the gain is decoder-probe
consistency and not a property of the target if the placebo's help rate is within 0.05 of S_model's; the in-sample
fit is not the driver if oof:S_model's help rate is within 0.05 of S_model's.
"""

from typing import Any, Dict, Optional, Tuple, cast

import numpy as np
from scipy.stats import binomtest, ortho_group
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from curvyprobes.stats import min_degree_independent, overlap_matrix


GEOMETRIES = ("S_model", "shuffle", "rot_normal", "rot_tangent")


VARIANTS = ("S",) + GEOMETRIES + tuple(f"placebo:{g}" for g in GEOMETRIES) + ("oof:S", "oof:S_model")


THIN_THRESHOLD = 0.05  # pairwise neighbourhood overlap, as paper/generate/counterfactual_gen.py


# The shuffle partners draw from default_rng([seed, STREAM]) and label i from default_rng([seed, STREAM, i]). numpy's
# SeedSequence zero-pads its entropy, so label 0's stream equals the partner stream. The runner's own stream
# default_rng(seed) is untouched.
STREAM = 1


def centred(v: np.ndarray) -> np.ndarray:
    return v - v.mean()


def matched(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """q centred and rescaled to the centred amplitude of ref on the same neighbours."""
    q = centred(q)
    return cast(np.ndarray, q * (np.linalg.norm(centred(ref)) / max(float(np.linalg.norm(q)), 1e-300)))


def split_weight(
    W: np.ndarray, J: np.ndarray, ginv: np.ndarray, xhat: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each row of W split at the anchor into tangent, radial and in-sphere normal parts, as scaling_at_anchor."""
    WT = W @ J @ ginv @ J.T
    WN = W - WT
    Wrad = np.outer(WN @ xhat, xhat)
    return WT, Wrad, WN - Wrad


def in_sphere(II: np.ndarray, xhat: np.ndarray) -> np.ndarray:
    """II^S: the second fundamental form with its radial component removed."""
    return cast(np.ndarray, II - np.einsum("a,ij->aij", xhat, np.einsum("aij,a->ij", II, xhat)))


def quadratic(u: np.ndarray, A: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, 0.5 * np.einsum("ki,ij,kj->k", u, A, u))


def normal_direction(
    wS: np.ndarray, J: np.ndarray, ginv: np.ndarray, xhat: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """R^T w_S for a Haar rotation R of the in-sphere normal space: uniform on its sphere of radius |w_S|."""
    v = rng.standard_normal(size=(wS.shape[0],))
    v -= J @ (ginv @ (J.T @ v))
    v -= (v @ xhat) * xhat
    return cast(np.ndarray, v * (np.linalg.norm(wS) / max(float(np.linalg.norm(v)), 1e-300)))


def rotate_tangent(A: np.ndarray, g: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The form A conjugated by the rotation Q of the chart in a g-orthonormal frame (g = L L^T, u' = L^T u)."""
    L = np.linalg.cholesky(g)
    Li = np.linalg.inv(L)
    return cast(np.ndarray, L @ (Q.T @ (Li @ A @ Li.T) @ Q) @ L.T)


def control_forms(
    wS: np.ndarray,
    II_S: np.ndarray,
    II_S_other: np.ndarray,
    J: np.ndarray,
    g: np.ndarray,
    ginv: np.ndarray,
    xhat: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """The d x d forms of the four geometries, before amplitude matching."""
    A = np.einsum("aij,a->ij", II_S, wS)
    v = normal_direction(wS, J, ginv, xhat, rng)
    Q = ortho_group.rvs(g.shape[0], random_state=rng)
    return {
        "S_model": A,
        "shuffle": np.einsum("aij,a->ij", II_S_other, wS),
        "rot_normal": np.einsum("aij,a->ij", II_S, v),
        "rot_tangent": rotate_tangent(A, g, Q),
    }


def controls_at_anchor(
    Xn: np.ndarray,
    yn: np.ndarray,
    x0: np.ndarray,
    w: np.ndarray,
    J: np.ndarray,
    g: np.ndarray,
    ginv: np.ndarray,
    II: np.ndarray,
    xhat: np.ndarray,
    II_S_other: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
    fold: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, Tuple[float, float, float]]:
    """(<e0, q_c>, |q_c|^2, SST) per variant at one anchor; SSE(t) = |e0 - t q_c|^2 with the local intercept refit.

    W, b are the fold fits and fold[k] the fold that held neighbour k out."""
    u = (Xn - x0[None, :]) @ J @ ginv
    II_S = in_sphere(II, xhat)
    (wT,), (w_rad,), (wS,) = split_weight(w[None, :], J, ginv, xhat)
    forms = control_forms(wS, II_S, II_S_other, J, g, ginv, xhat, rng)
    qS = centred(quadratic(u, forms["S_model"]))
    qs = {"S_model": qS, **{name: matched(quadratic(u, forms[name]), qS) for name in GEOMETRIES[1:]}}
    normal = centred(Xn @ wS)  # the fitted in-sphere normal readout: y - base when y is the probe's own prediction
    e0 = centred(yn - Xn @ (wT + w_rad))
    sst = float((centred(yn) ** 2).sum())
    sst_placebo = float((centred(Xn @ w) ** 2).sum())
    out = {"S": (float(e0 @ normal), float(normal @ normal), sst)}
    for name, q in qs.items():
        out[name] = (float(e0 @ q), float(q @ q), sst)
        out[f"placebo:{name}"] = (float(normal @ q), float(q @ q), sst_placebo)
    WT, Wrad, WS = split_weight(W, J, ginv, xhat)
    e0 = centred(yn - np.einsum("ka,ka->k", Xn, (WT + Wrad)[fold]) - b[fold])
    A_f = np.einsum("aij,fa->fij", II_S, WS)
    for name, q in (
        ("oof:S", centred(np.einsum("ka,ka->k", Xn, WS[fold]))),
        ("oof:S_model", centred(0.5 * np.einsum("ki,kij,kj->k", u, A_f[fold], u))),
    ):
        out[name] = (float(e0 @ q), float(q @ q), sst)
    return out


def fold_fits(
    X: np.ndarray, y: np.ndarray, alpha: float, n_folds: int, fold_seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge fits on the finite rows with each fold held out: weights [fold, D], intercepts [fold] and each row's
    fold (-1 where y is not finite). The fold structure is that of probes.ridge.oof_predictions_finite."""
    fin = np.flatnonzero(np.isfinite(y))
    W, b, fold = np.zeros((n_folds, X.shape[1])), np.zeros(n_folds), np.full(y.shape[0], -1)
    splits = KFold(n_splits=n_folds, shuffle=True, random_state=fold_seed).split(fin)
    for f, (train, test) in enumerate(splits):
        ridge = Ridge(alpha=alpha).fit(X[fin[train]], y[fin[train]])
        W[f], b[f], fold[fin[test]] = ridge.coef_, ridge.intercept_, f
    return W, b, fold


def pick_partners(ov: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each anchor another anchor whose neighbourhood shares no point with it, drawn uniformly; where every
    other anchor overlaps, the least-overlapping one."""
    off = ov + np.where(np.eye(ov.shape[0], dtype=bool), np.inf, 0.0)
    partner = np.argmin(off, axis=1)
    for i in range(ov.shape[0]):
        free = np.flatnonzero(off[i] == 0.0)
        if free.size:
            partner[i] = rng.choice(free)
    return cast(np.ndarray, partner)


def prepare(neigh: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    """What the controls share across labels: the overlap matrix, the thinned anchors and the shuffle partners."""
    ov = overlap_matrix(neigh)
    partner = pick_partners(ov, np.random.default_rng([seed, STREAM]))
    return {
        "overlap": ov,
        "keep": min_degree_independent(ov, THIN_THRESHOLD),
        "partner": partner,
        "partner_overlap": ov[np.arange(ov.shape[0]), partner],
    }


def summarise(
    eq: np.ndarray, qq: np.ndarray, sst: np.ndarray, keep: np.ndarray, ref_gain: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """The paper's intervention columns for one variant, and the paired comparison with ref_gain (S_model's change
    in local R^2 at t = 1) where the two share a target."""
    m = np.isfinite(eq)
    gain, loss = (2 * eq - qq) / np.maximum(sst, 1e-300), (-2 * eq - qq) / np.maximum(sst, 1e-300)
    thin = m & keep
    n = int(thin.sum())
    k_help, k_hurt = int((gain[thin] > 0).sum()), int((loss[thin] < 0).sum())
    s: Dict[str, Any] = {
        "n": int(m.sum()),
        "help": float(np.mean(gain[m] > 0)),
        "hurt": float(np.mean(loss[m] < 0)),
        "dR2_pos_p50": float(np.median(gain[m])),
        "dR2_neg_p50": float(np.median(loss[m])),
        "t_star_p50": float(np.median(eq[m] / np.maximum(qq[m], 1e-300))),
        "thin_n": n,
        "thin_help": k_help / n,
        "thin_hurt": k_hurt / n,
        "thin_p_help": float(binomtest(k_help, n, 0.5, alternative="greater").pvalue),
        "thin_p_hurt": float(binomtest(k_hurt, n, 0.5, alternative="greater").pvalue),
    }
    if ref_gain is not None:
        k_real = int((ref_gain[thin] > gain[thin]).sum())
        s["real_beats"] = float(np.mean(ref_gain[m] > gain[m]))
        s["thin_real_beats"] = k_real / n
        s["thin_p_real_beats"] = float(binomtest(k_real, n, 0.5).pvalue)
    return s


def run_label(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    alpha: float,
    a: np.ndarray,
    neigh: np.ndarray,
    geo: Dict[str, np.ndarray],
    xhat: np.ndarray,
    prep: Dict[str, np.ndarray],
    n_folds: int,
    fold_seed: int,
    min_finite: int,
    rng: np.random.Generator,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """One label's control row and per-anchor arrays ({variant}:{eq,qq,sst}); the anchor loop is the runner's."""
    W, b, fold = fold_fits(X, y, alpha, n_folds, fold_seed)
    fin = fold >= 0
    oof = np.einsum("ka,ka->k", X[fin], W[fold[fin]]) + b[fold[fin]]
    per = {v: np.full((3, len(a)), np.nan) for v in VARIANTS}
    for i in range(len(a)):
        idx = neigh[i]
        m = np.isfinite(y[idx])
        if m.sum() < min_finite:
            continue
        p = prep["partner"][i]
        sc = controls_at_anchor(
            X[idx][m],
            y[idx][m],
            X[a[i]],
            w,
            geo["J"][i],
            geo["g"][i],
            geo["ginv"][i],
            geo["II"][i],
            xhat[i],
            in_sphere(geo["II"][p], xhat[p]),
            W,
            b,
            fold[idx][m],
            rng,
        )
        for v in VARIANTS:
            per[v][:, i] = sc[v]
    real_gain = (2 * per["S_model"][0] - per["S_model"][1]) / np.maximum(per["S_model"][2], 1e-300)
    paired = [v for v in VARIANTS if not v.startswith("placebo:") and v != "S_model"]
    summ = {
        v: summarise(per[v][0], per[v][1], per[v][2], prep["keep"], real_gain if v in paired else None)
        for v in VARIANTS
    }
    row = {
        "global_oof_r2": float(1.0 - ((y[fin] - oof) ** 2).sum() / ((y[fin] - y[fin].mean()) ** 2).sum()),
        "variants": summ,
    }
    arrays = {f"{v}:{key}": per[v][j] for v in VARIANTS for j, key in enumerate(("eq", "qq", "sst"))}
    return row, arrays


def environment(prep: Dict[str, np.ndarray], n_folds: int, fold_seed: int) -> Dict[str, Any]:
    """What the environment row says about the controls."""
    return {
        "variants": list(VARIANTS),
        "thin_threshold": THIN_THRESHOLD,
        "n_thin": int(prep["keep"].sum()),
        "partner_overlap_max": float(prep["partner_overlap"].max()),
        "n_folds": n_folds,
        "fold_seed": fold_seed,
        "stream": STREAM,
    }


def table(name: str, row: Dict[str, Any], seconds: float) -> str:
    """The control row as the runner prints it."""
    lines = [
        f"[{name}] controls: global out-of-fold R2 {row['global_oof_r2']:.3f}; {seconds:.0f}s",
        f"{'variant':20s} {'help':>5s} {'hurt':>5s} {'dR2(+1)':>8s} {'dR2(-1)':>8s} {'t*':>6s} | {'thin n':>6s} {'help':>5s} {'p':>8s} | real beats",
    ]
    for v, s in row["variants"].items():
        beats = f"{s['thin_real_beats']:.2f} p={s['thin_p_real_beats']:.1e}" if "thin_real_beats" in s else "--"
        lines.append(
            f"{v:20s} {s['help']:5.2f} {s['hurt']:5.2f} {s['dR2_pos_p50']:+8.4f} {s['dR2_neg_p50']:+8.4f} {s['t_star_p50']:6.2f} | "
            f"{s['thin_n']:6d} {s['thin_help']:5.2f} {s['thin_p_help']:8.1e} | {beats}"
        )
    return "\n".join(lines)
