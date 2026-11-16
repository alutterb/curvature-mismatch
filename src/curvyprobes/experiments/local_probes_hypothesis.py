"""The owner's test of the local-probe stage: does the optimal probe read less of a neighbourhood where its shadow is larger?

The shadow of a neighbourhood is the curvature of the label that the optimal probe cannot reach there, from stage R1's
cross-fit sums at one anchor: with alignment = N^2 / (HH KK) and size = N / KK,

  shape gap     1 - alignment                     the share of the label's curvature energy of another kind
  length error  alignment (1 - 1/size)^2          the part of the right kind that the probe bends too little or much

and their sum is |H - K|^2 / |H|^2. At an anchor where HH or KK is not positive the two are not defined.

We rank anchors by a shadow quantity and by the optimal probe's local R^2 and take the Spearman correlation, raw and
partial on ranks under the paper's controls (local label variance, the count of finite neighbours, the log radius at
five neighbourhood sizes; stats.partial_spearman), with the Freedman-Lane permutation p of the partial
(stats.partial_row_with_raw) and a block-bootstrap interval. The same statistic for each linear twin, with the twin's
own shadow, local R^2 and variance, is the null: a twin has no curvature of its own, so its association is what
noise and geometry give. Design and statements: curvature-experiment/results/local-probes/PREREGISTRATION.md.
"""

from typing import Any, Dict, List, Sequence

import numpy as np

from curvyprobes.experiments.local_probes_fit import ARMS, PARTS, PENALTIES, REFITS
from curvyprobes.experiments.planted_labels import interval, mark
from curvyprobes.stats import partial_row_with_raw, partial_spearman


def shadow(N: np.ndarray, HH: np.ndarray, KK: np.ndarray) -> Dict[str, np.ndarray]:
    """Shape gap and length error per anchor from one anchor's sums (b,); NaN where HH or KK is not positive."""
    ok = (HH > 0) & (KK > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        alignment = np.where(ok, N * N / (HH * KK), np.nan)
        size = np.where(ok, N / KK, np.nan)
    return {"alignment": alignment, "shape_gap": 1.0 - alignment, "length_error": alignment * (1.0 - 1.0 / size) ** 2}


def boot_partial(x: np.ndarray, y: np.ndarray, Z: np.ndarray, W: np.ndarray) -> List[float]:
    """The 2.5 to 97.5 percentile interval of the partial Spearman over block-bootstrap resamples of the anchors (W:
    counts (r, b)); an anchor drawn twice enters twice."""
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    reps = []
    for counts in W[:, ok].astype(np.int64):
        take = np.repeat(np.flatnonzero(ok), counts)
        try:
            reps.append(partial_spearman(x[take], y[take], Z[take]))
        except ValueError:
            reps.append(np.nan)
    return list(interval(np.array(reps)))


def association(
    x: np.ndarray, y: np.ndarray, Z: np.ndarray, W: np.ndarray, n_perm: int, with_p: bool = True
) -> Dict[str, Any]:
    """Raw and partial Spearman of x against y under the controls Z, with the Freedman-Lane p of the partial and its
    bootstrap interval; without ``with_p`` the partial alone (the twins' null needs no p)."""
    if with_p:
        out = partial_row_with_raw(x, y, Z, n_perm)
        out["interval"] = boot_partial(x, y, Z, W)
        return {k: v for k, v in out.items() if k != "reason"}
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    try:
        partial = partial_spearman(x[ok], y[ok], Z[ok])
    except ValueError:  # too few anchors, or controls that explain everything: undefined, as in partial_row
        partial = float("nan")
    return {"n_finite": int(ok.sum()), "partial": partial}


def controls(arrays: Dict[str, np.ndarray], prefix: str, col: int) -> np.ndarray:
    """The paper's controls for target ``col`` of a label: log radius at five sizes, local variance, count."""
    return np.column_stack(
        [arrays["log_radius"], arrays[f"{prefix}_local_variance"][:, col], arrays[f"{prefix}_n_finite"]]
    ).astype(np.float64)


def per_anchor_gain(arrays: Dict[str, np.ndarray], prefix: str, a: int, refit: str, part: str, col: int) -> np.ndarray:
    """A refit's held-out gain over "level" at each anchor, one part, in units of the anchor's own held-out sst."""
    g = arrays[f"{prefix}_gain"][:, a, REFITS.index(refit), PARTS.index(part), col].astype(np.float64)
    return g / arrays[f"{prefix}_sst"][:, col].astype(np.float64)


def unread_share(arrays: Dict[str, np.ndarray], prefix: str, a: int, arm: str, col: int, n_splits: int) -> np.ndarray:
    """An arm's unread curvature at each anchor in units of the anchor's held-out label variance."""
    rows = arrays[f"{prefix}_n_finite"].astype(np.float64) * n_splits
    u = arrays[f"{prefix}_unread"][:, a, ARMS.index(arm), col].astype(np.float64)
    return u * rows / arrays[f"{prefix}_sst"][:, col].astype(np.float64)


def owner_rows(
    arrays: Dict[str, np.ndarray],
    prefix: str,
    W: np.ndarray,
    views: Dict[str, int],
    n_twins: int,
    n_splits: int,
    n_perm: int,
    a: int = PENALTIES.index("tuned"),
    with_p: bool = True,
) -> Dict[str, Any]:
    """Every association of the owner's test for one label (target 0) and its twins (targets 2 to 1 + n_twins), at
    penalty index a (the tuned one):

    - shadow against the optimal probe's local R^2: shape gap and length error, in each of ``views``;
    - the bend refit's curved gain against the alignment (all patterns): larger where alignment is lower?;
    - each refit's held-out gain against the optimal probe's unread curvature: does it land where the shadow was?

    For the label: raw and partial Spearman, Freedman-Lane p, interval. For each twin: the partial alone. Without
    ``with_p`` the label's partial alone too (the replication notebook reads p and the interval from the record)."""
    targets = {"label": 0, **{f"twin_{j}": 2 + j for j in range(n_twins)}}
    out: Dict[str, Any] = {}
    N, HH, KK = (arrays[f"{prefix}_{k}"].astype(np.float64) for k in ("N", "HH", "KK"))
    for name, col in targets.items():
        Z = controls(arrays, prefix, col)
        r2 = arrays[f"{prefix}_local_r2"][:, a, col].astype(np.float64)
        entry: Dict[str, Any] = {}
        sh_all = None
        for view, v in views.items():
            sh = shadow(N[:, a, 0, col, v], HH[:, col, v], KK[:, a, 0, col, v])
            if view == "all":
                sh_all = sh
            for q in ("shape_gap", "length_error"):
                entry[f"{q}:{view}"] = association(sh[q], r2, Z, W, n_perm, with_p and name == "label")
        assert sh_all is not None
        bend_curved = per_anchor_gain(arrays, prefix, a, "bend", "curved", col)
        entry["bend_curved_gain:alignment"] = association(
            bend_curved, sh_all["alignment"], Z, W, n_perm, with_p and name == "label"
        )
        shadow_var = unread_share(arrays, prefix, a, "level", col, n_splits)
        for refit in REFITS:
            total = np.sum([per_anchor_gain(arrays, prefix, a, refit, p, col) for p in PARTS], axis=0)
            entry[f"{refit}_gain:unread"] = association(total, shadow_var, Z, W, n_perm, with_p and name == "label")
        out[name] = entry
    return out


def twin_range(rows: Dict[str, Any], key: str, n_twins: int) -> List[float]:
    """The range of the twins' partial Spearman for one association: the null a label's value is read against."""
    vals = [rows[f"twin_{j}"][key]["partial"] for j in range(n_twins)]
    return [float(np.nanmin(vals)), float(np.nanmax(vals))]


def summarise(rows: Dict[str, Any], n_twins: int) -> Dict[str, Dict[str, Any]]:
    """For each association: the label's partial, p and interval, and the twins' range."""
    out = {}
    for key, lab in rows["label"].items():
        out[key] = {
            "raw": lab.get("raw_rho"),
            "partial": lab.get("partial"),
            "p": lab.get("p"),
            "interval": lab.get("interval"),
            "n": lab.get("n_finite"),
            "twin_range": twin_range(rows, key, n_twins),
        }
    return out


def views_of(names: Sequence[str]) -> Dict[str, int]:
    """Positions of the all-patterns view, the strong band and the weak band among stage R1's view names."""
    return {"all": list(names).index("all"), "strong": list(names).index("strong"), "weak": list(names).index("weak")}


H_STATEMENTS = (
    (
        "H1",
        "shape_gap:all",
        -1,
        "the shape gap over all patterns is negatively associated with the optimal probe's local R^2",
    ),
    (
        "H2",
        "length_error:all",
        -1,
        "the length error over all patterns is negatively associated with the optimal probe's local R^2",
    ),
    (
        "H3",
        "bend_curved_gain:alignment",
        -1,
        "the bend refit's curved gain is negatively associated with the alignment",
    ),
    (
        "H4",
        "quad_gain:unread",
        1,
        "the ceiling's gain is positively associated with the optimal probe's unread curvature",
    ),
)


def hypothesis_marks(name: str, summary: Dict[str, Dict[str, Any]], alpha: float = 0.05) -> List[Dict[str, Any]]:
    """The owner's test as stated: for each statement, established when the label's partial Spearman has the stated
    sign, its Freedman-Lane p is below ``alpha``, its interval excludes zero and it lies beyond the twins' range."""
    out = []
    for id_, key, sign, statement in H_STATEMENTS:
        s = summary[key]
        lo, hi = s["interval"]
        beyond = s["partial"] < s["twin_range"][0] if sign < 0 else s["partial"] > s["twin_range"][1]
        excludes = hi < 0.0 if sign < 0 else lo > 0.0
        ok = sign * s["partial"] > 0 and s["p"] < alpha and excludes and beyond
        out.append(
            mark(f"{id_}:{name}", f"{statement}, established", [s["partial"], s["p"], lo, hi, *s["twin_range"]], ok)
        )
    return out
