"""Pooled statistics and marks of the local-probe stage, from the per-anchor sums of local_probes_fit.anchor_arms.

Every statistic is a ratio of sums over anchors, with the 2.5 to 97.5 percentile interval of the block bootstrap over
anchors (real_r1_summary.ratio). For a group of targets the sums are pooled over the group:

- local R^2 of an arm: 1 - sum sse / sum sst over the held-out halves;
- the gain of a refit over "level", and its straight-line, curved and off-chart parts, in units of sum sst;
- stage R1's capture, alignment and size of each arm by view;
- the unread share of an arm: its unread curvature over the label's own curvature, both in patch variance;
- the predicted gain of a refit: the unread curvature it removes, in units of the held-out label variance;
- the bend ratio: the bend refit's fitted bends against the optimal probe's unread pattern amounts, cross-fit.

The gate's tolerances and its marks are those of curvature-experiment/results/local-probes/PREREGISTRATION.md.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple, cast

import numpy as np
from scipy.stats import spearmanr

from curvyprobes.experiments.local_probes_fit import ARMS, PARTS, PENALTIES, REFITS
from curvyprobes.experiments.planted_labels import interval, mark
from curvyprobes.experiments.real_r1_summary import ratio, view_names


@dataclass(frozen=True, slots=True)
class GateTolerances:
    """The gate's pass conditions, at the tuned penalty unless stated."""

    linear_gain_max: float = 0.002  # every refit's gain over "level" on the linear targets, noise-free and noisy
    straight_share_max: float = 0.10  # |straight-line part| over the curved part, planted quadratics, both penalties
    straight_floor: float = 0.0005  # ... or at most this, in local R^2, where the curved part is near zero
    removed_clean_min: float = 0.9  # share of the planted unread curvature "sheet" and "quad" remove, noise-free
    removed_noisy_min: float = (
        0.3  # the same with noise: "quad" on curvature in every pattern, "sheet" in the strong band
    )
    predicted_within: float = 0.15  # realised curved gain over predicted gain, "sheet" and "quad", within 1 of this
    split_within: float = 0.10  # the oracle step's curved part, returned over planted, within 1 of this


TOLERANCES = GateTolerances()


def stat(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> Dict[str, float]:
    """sum num / sum den over anchors with its interval; num, den (b,)."""
    value, reps = ratio(num[:, None], den[:, None], W)
    lo, hi = interval(reps[:, 0])
    return {"value": float(value[0]), "lo": lo, "hi": hi}


def _rows_held_out(sums: Dict[str, np.ndarray], n_splits: int) -> np.ndarray:
    """(b,) held-out rows per anchor and target: every finite row is held out once per split."""
    return cast(np.ndarray, np.nan_to_num(sums["n_finite"]).astype(np.float64) * n_splits)


def finite(sums: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The per-anchor sums with an anchor that did not enter (NaN) counted as zero, as every pooled sum needs."""
    return {k: np.nan_to_num(v) for k, v in sums.items()}


def group_stats(
    sums: Dict[str, np.ndarray], cols: Sequence[int], a: int, W: np.ndarray, n_splits: int
) -> Dict[str, Any]:
    """The pooled statistics of the targets ``cols`` at penalty index a, from sums passed through ``finite``."""
    sl = list(cols)
    S = sums
    sst = S["sst"][:, sl].sum(1)
    out: Dict[str, Any] = {"local_r2": {}, "gain": {}, "capture": {}, "alignment": {}, "size": {}, "unread_share": {}}
    for r, arm in enumerate(ARMS):
        out["local_r2"][arm] = stat(sst - S["sse"][:, a, r, sl].sum(1), sst, W)
        N, KK = S["N"][:, a, r, sl].sum(1), S["KK"][:, a, r, sl].sum(1)
        HH = S["HH"][:, sl].sum(1)
        n, hh, kk = N.sum(0), HH.sum(0), KK.sum(0)
        out["capture"][arm] = [stat(N[:, v], HH[:, v], W) for v in range(N.shape[1])]
        out["alignment"][arm], out["size"][arm] = (n * n / (hh * kk)).tolist(), (n / kk).tolist()
        out["unread_share"][arm] = stat(S["unread"][:, a, r, sl].sum(1), S["curved"][:, sl].sum(1), W)
    rows = _rows_held_out(sums, n_splits)  # unread and curved energies are per row; sst sums over held-out rows
    level = ARMS.index("level")
    out["predicted_gain"] = {}
    for f, refit in enumerate(REFITS):
        g = S["gain"][:, a, f][:, :, sl].sum(2)  # (b, 3)
        out["gain"][refit] = {
            "total": stat(g.sum(1), sst, W),
            **{p: stat(g[:, i], sst, W) for i, p in enumerate(PARTS)},
        }
        removed = (S["unread"][:, a, level, sl] - S["unread"][:, a, ARMS.index(refit), sl]).sum(1)
        out["predicted_gain"][refit] = stat(removed * rows, sst, W)
        arg = S["arg"][:, a, f][:, sl].sum((0, 1))
        out.setdefault("no_correction_share", {})[refit] = float(arg[-1] / arg.sum())
    bvu = S["bend_vs_unread"][:, a][:, :, sl].sum(2)  # (b, 2)
    out["bend_ratio"] = stat(bvu[:, 0], bvu[:, 1], W)
    out["label_curved_share"] = stat(S["curved"][:, sl].sum(1) * rows, sst, W)
    return out


def arms_row(sums: Dict[str, np.ndarray], W: np.ndarray, names: Sequence[str], cfg: Any) -> Dict[str, Any]:
    """Pooled statistics of every target, at each penalty; names (t,) label the target columns."""
    n_splits = cfg.local.r1.n_splits
    entered = int(np.isfinite(sums["sst"][:, 0]).sum())
    sums = finite(sums)
    return {
        "views": view_names(cfg.local.r1),
        "n_anchors_entered": entered,
        "targets": {
            name: {pen: group_stats(sums, [j], a, W, n_splits) for a, pen in enumerate(PENALTIES)}
            for j, name in enumerate(names)
        },
    }


def gate_groups(cfg: Any) -> Dict[str, List[int]]:
    """Columns of the gate's targets: stage R1's linear targets (by direction: noise-free, then its noisy copies),
    then the planted quadratics on noisy targets (in every pattern, then in the strong band), then on noise-free ones."""
    r1, g = cfg.local.r1, cfg.gate
    width = 1 + r1.gate_n_draws
    n_lin = (len(r1.gate_principal) + r1.gate_n_random) * width
    p = g.n_planted
    return {
        "linear_noise_free": list(range(0, n_lin, width)),
        "linear_noisy": [j for j in range(n_lin) if j % width],
        "planted_noisy_all": list(range(n_lin, n_lin + p)),
        "planted_noisy_strong": list(range(n_lin + p, n_lin + 2 * p)),
        "planted_noise_free_all": list(range(n_lin + 2 * p, n_lin + 3 * p)),
        "planted_noise_free_strong": list(range(n_lin + 3 * p, n_lin + 4 * p)),
    }


def gate_row(
    sums: Dict[str, np.ndarray], W: np.ndarray, facts: Dict[str, Any], cfg: Any, tol: GateTolerances = TOLERANCES
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The gate's record entry and its marks, from the per-anchor sums with each of ``gate_groups``' targets pooled
    into one column (``pool_targets``), as the record keeps them. Statements at the tuned penalty unless stated."""
    split = np.nansum(sums["oracle_split"], axis=0)  # (a, 2, 3, t)
    shares = np.nanmedian(sums["normal_shares"], axis=0)  # (3, m)
    held = np.nanmedian(sums["heldout_shares"], axis=0)  # (3, m)
    sums = finite(sums)
    groups = gate_groups(cfg)
    n_splits = cfg.local.r1.n_splits
    stats = {
        pen: {g: group_stats(sums, [i], a, W, n_splits) for i, g in enumerate(groups)}
        for a, pen in enumerate(PENALTIES)
    }
    T = stats["tuned"]
    planted = [g for g in groups if g.startswith("planted")]
    linear_gain = max(T[g]["gain"][f]["total"]["value"] for g in ("linear_noise_free", "linear_noisy") for f in REFITS)
    # |straight-line part| beyond max(share x curved part, floor): the floor keeps a refit that chose no correction (a
    # curved part near zero) from failing on rounding
    straight = max(
        abs(stats[pen][g]["gain"][f]["straight"]["value"])
        - max(tol.straight_share_max * stats[pen][g]["gain"][f]["curved"]["value"], tol.straight_floor)
        for pen in stats
        for g in planted
        for f in REFITS
    )
    removed = {
        (g, f): 1.0 - T[g]["unread_share"][f]["value"] / T[g]["unread_share"]["level"]["value"]
        for g in planted
        for f in REFITS
    }
    removed_clean = min(removed[(g, f)] for g in planted if "noise_free" in g for f in ("sheet", "quad"))
    removed_noisy = [removed[("planted_noisy_all", "quad")], removed[("planted_noisy_strong", "sheet")]]
    predicted = [
        stats[pen][g]["gain"][f]["curved"]["value"] / stats[pen][g]["predicted_gain"][f]["value"]
        for pen in stats for g in planted for f in ("sheet", "quad")
    ]  # fmt: skip
    split_ratio = [float(split[a, 0, 1].sum() / split[a, 1, 1].sum()) for a in range(split.shape[0])]
    split_straight = float(split[0, 0, 0].sum() / split[0, 1, 0].sum())  # at the fixed penalty the probe's slope is off
    bands = cfg.local.r1.views(shares.shape[1])
    checks = {
        "linear_gain_max": linear_gain,
        "straight_excess_max": straight,
        "removed_share": {f"{g}:{f}": v for (g, f), v in removed.items()},
        "predicted_ratio_range": [min(predicted), max(predicted)],
        "split_curved_ratio": split_ratio,
        "split_straight_ratio_fixed": split_straight,
    }
    marks = [
        mark("G1", f"on the linear targets no refit gains more than {tol.linear_gain_max} of local R^2 over level at the "
             "tuned penalty", linear_gain, linear_gain <= tol.linear_gain_max),
        mark("G2", f"after residualization the straight-line part of every refit's gain on the planted quadratics is "
             f"at most {tol.straight_share_max} of its curved part or {tol.straight_floor} of local R^2, at both "
             "penalties", straight, straight <= 0.0),
        mark("G3", f"the sheet and quadratic refits remove at least {tol.removed_clean_min} of the unread curvature of the "
             f"noise-free planted quadratics; with noise, the quadratic refit at least {tol.removed_noisy_min} of "
             f"curvature planted in every pattern and the sheet refit at least {tol.removed_noisy_min} of curvature "
             "planted in the strong band", [removed_clean, *removed_noisy],
             removed_clean >= tol.removed_clean_min and min(removed_noisy) >= tol.removed_noisy_min),
        mark("G4", f"on the planted quadratics the realised curved gain of the sheet and quadratic refits is the "
             f"predicted gain within a factor 1 +- {tol.predicted_within}", checks["predicted_ratio_range"],
             all(abs(p - 1.0) <= tol.predicted_within for p in predicted)),
        mark("G5", f"the gain split returns the planted curved part within {tol.split_within} at both penalties, and the "
             f"planted straight-line part at the fixed penalty", [*split_ratio, split_straight],
             all(abs(v - 1.0) <= tol.split_within for v in [*split_ratio, split_straight])),
    ]  # fmt: skip
    row = {
        "row": "gate",
        **facts,
        "checks": checks,
        "groups": stats,
        "normal_coordinate_shares": {
            name: {
                "decoder_height": float(np.median(shares[0, lo:hi])),
                "chart_quadratic": float(np.median(shares[1, lo:hi])),
                "slope": float(np.median(shares[2, lo:hi])),
                **{key: float(np.median(held[j, lo:hi])) for j, key in enumerate(HELD_OUT)},
            }
            for name, (lo, hi) in zip(view_names(cfg.local.r1), bands)
        },  # fmt: skip
    }
    return row, marks


HELD_OUT = ("decoder_height_heldout", "chart_quadratic_heldout", "chart_quadratic_ridge_heldout")
"""The rows of ``local_probes_fit.heldout_shares``, as the gate row names their band medians."""


@dataclass(frozen=True, slots=True)
class WallStatements:
    """The bounds of the pre-registered statements on the wall (PREREGISTRATION.md, section 9: D1, D2, W1)."""

    ridge_excess_max: float = 0.05  # D2: the ridge chart quadratic above the decoder's height, strong band, held out
    min_bands: int = 4  # W1: the fewest bands read for the rank correlation to be read


WALL = WallStatements()


def data_side_marks(gate: Dict[str, Any], cfg: Any, st: WallStatements = WALL) -> List[Dict[str, Any]]:
    """D1 and D2 from the gate row's held-out shares of the normal coordinates, medians over anchors by band."""
    shares = gate["normal_coordinate_shares"]
    bands = view_names(cfg.local.r1)[: len(cfg.local.r1.bands)]
    plain = [shares[b]["decoder_height_heldout"] - shares[b]["chart_quadratic_heldout"] for b in bands]
    excess = shares["strong"]["chart_quadratic_ridge_heldout"] - shares["strong"]["decoder_height_heldout"]
    return [
        mark("D1", "held out, the decoder's height explains at least as much of a normal coordinate as a least-squares "
             "chart quadratic, in each of the eight bands", plain, min(plain) >= 0.0),
        mark("D2", f"held out, a ridge chart quadratic explains at most {st.ridge_excess_max} more of a normal "
             "coordinate than the decoder's height, in the strong band", excess, excess <= st.ridge_excess_max),
    ]  # fmt: skip


def wall_mark(
    name: str, sums: Dict[str, np.ndarray], W: np.ndarray, height: Sequence[float], cfg: Any, st: WallStatements = WALL
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """W1 for one label at the tuned penalty. In each of stage R1's bands the bend refit's reach: its capture minus the
    optimal probe's over the sheet refit's capture minus the optimal probe's, a ratio of pooled sums. A band is read
    when the sheet refit's added capture is at least the half-width of its interval. ``height``: the decoder height's
    share of a normal coordinate by band (the gate row). W1: the Spearman correlation of reach with height over the
    bands read is positive, with at least ``min_bands`` read."""
    a = PENALTIES.index("tuned")
    S = finite(sums)
    N, HH = S["N"][:, a, :, 0], S["HH"][:, 0]  # (b, r, v), (b, v): the label
    o, b, sh = (ARMS.index(x) for x in ("optimal", "bend", "sheet"))
    reach, added, read = [], [], []
    for v in range(len(cfg.local.r1.bands)):
        add = stat(N[:, sh, v] - N[:, o, v], HH[:, v], W)
        reach.append(stat(N[:, b, v] - N[:, o, v], N[:, sh, v] - N[:, o, v], W))
        added.append(add)
        read.append(bool(add["value"] >= 0.5 * (add["hi"] - add["lo"])))
    kept = [v for v in range(len(read)) if read[v]]
    rho = float("nan")
    if len(kept) >= st.min_bands:
        rho = float(spearmanr([reach[v]["value"] for v in kept], [height[v] for v in kept])[0])
    checks = {"reach": reach, "sheet_added_capture": added, "band_read": read, "height_share": list(height), "rho": rho}
    m = mark(f"W1:{name}", "the bend refit's reach rises with the decoder height's share of the normal coordinate "
             f"across the bands read (Spearman above zero, at least {st.min_bands} bands)", [rho, len(kept)], rho > 0.0)  # fmt: skip
    return checks, m


@dataclass(frozen=True, slots=True)
class LabelStatements:
    """The bounds of the pre-registered statements on a real label (PREREGISTRATION.md, section 9)."""

    twin_gain_max: float = 0.002  # T1
    r1_capture_within: float = 0.001  # T2
    ceiling_range: Tuple[float, float] = (0.002, 0.03)  # N2
    bend_share_max: float = 0.5  # N3: bend's curved gain over the ceiling's
    bend_total_max: float = 0.01  # N4
    bend_ratio_max: float = 0.3  # N5
    predicted_range: Tuple[float, float] = (0.6, 1.2)  # N6


STATEMENTS = LabelStatements()


def _divide(a: float, b: float) -> float:
    """a / b, NaN when b is 0: a ratio with nothing below it is not read (its mark fails, a falsifier is undetermined)."""
    return a / b if b != 0.0 else float("nan")


def _gain_ratio(sums: Dict[str, np.ndarray], a: int, refit: str, cols: Sequence[int], part: str = "") -> np.ndarray:
    """Per anchor (b, 2): a refit's gain (one part, or the total) and sst, summed over the targets ``cols``."""
    S = sums
    g = S["gain"][:, a, REFITS.index(refit)][:, :, list(cols)]  # (b, 3, c)
    g = g[:, PARTS.index(part)] if part else g.sum(1)
    return np.stack([g.sum(1), S["sst"][:, list(cols)].sum(1)], axis=1)


def label_minus_twin(sums: Dict[str, np.ndarray], a: int, refit: str, W: np.ndarray, n_twins: int) -> Dict[str, Any]:
    """A refit's gain on the label (target 0) minus on its twins pooled (targets 2 to 1 + n_twins), with the paired
    interval, and the twin range: each draw minus the other draws pooled."""
    lab = _gain_ratio(sums, a, refit, [0])
    twins = [_gain_ratio(sums, a, refit, [2 + j]) for j in range(n_twins)]
    pooled = np.sum(twins, axis=0)
    value = lab[:, 0].sum() / lab[:, 1].sum() - pooled[:, 0].sum() / pooled[:, 1].sum()
    reps = (W @ lab[:, 0]) / (W @ lab[:, 1]) - (W @ pooled[:, 0]) / (W @ pooled[:, 1])
    lo, hi = interval(reps)
    draws = [t[:, 0].sum() / t[:, 1].sum() - (pooled - t)[:, 0].sum() / (pooled - t)[:, 1].sum() for t in twins]
    return {"value": float(value), "lo": lo, "hi": hi, "twin_range": [float(min(draws)), float(max(draws))],
            "twin": float(pooled[:, 0].sum() / pooled[:, 1].sum())}  # fmt: skip


def label_marks(
    name: str, sums: Dict[str, np.ndarray], W: np.ndarray, r1_capture: Dict[str, float], cfg: Any,
    st: LabelStatements = STATEMENTS,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:  # fmt: skip
    """The pre-registered statements T1, T2, N1 to N6, F1, F2 for one label at the tuned penalty (index 1).
    ``r1_capture``: stage R1's committed capture over all patterns at the tuned penalty, for "label" and "twin"."""
    a, n_twins = PENALTIES.index("tuned"), cfg.local.r1.n_twins
    sums = finite(sums)
    twins = list(range(2, 2 + n_twins))
    lab = group_stats(sums, [0], a, W, cfg.local.r1.n_splits)
    tw = group_stats(sums, twins, a, W, cfg.local.r1.n_splits)
    diff = {f: label_minus_twin(sums, a, f, W, n_twins) for f in REFITS}
    twin_gain = max(tw["gain"][f]["total"]["value"] for f in REFITS)
    cap = {"label": lab["capture"]["optimal"][-1]["value"], "twin": tw["capture"]["optimal"][-1]["value"]}
    cap_gap = max(abs(cap[k] - r1_capture[k]) for k in cap)
    ceiling, bend = lab["gain"]["quad"], lab["gain"]["bend"]
    share = _divide(bend["curved"]["value"], ceiling["curved"]["value"])
    predicted = _divide(ceiling["curved"]["value"], lab["predicted_gain"]["quad"]["value"])
    lo, hi = st.ceiling_range
    plo, phi = st.predicted_range
    d = diff["quad"]
    marks = [
        mark(f"T1:{name}", f"on the twins no refit gains more than {st.twin_gain_max} of local R^2 over level", twin_gain,
             twin_gain <= st.twin_gain_max),
        mark(f"T2:{name}", f"the optimal probe's capture equals stage R1's within {st.r1_capture_within}, label and twins",
             cap_gap, cap_gap <= st.r1_capture_within),
        mark(f"N1:{name}", "the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range",
             [d["value"], d["lo"], d["hi"], d["twin_range"][1]], d["lo"] > 0.0 and d["value"] > d["twin_range"][1]),
        mark(f"N2:{name}", f"the ceiling's gain on the label is between {lo} and {hi} of local R^2",
             ceiling["total"]["value"], lo <= ceiling["total"]["value"] <= hi),
        mark(f"N3:{name}", f"the bend refit's curved gain is less than {st.bend_share_max} of the ceiling's", share,
             share < st.bend_share_max),
        mark(f"N4:{name}", f"the bend refit's total gain on the label is below {st.bend_total_max}",
             bend["total"]["value"], bend["total"]["value"] < st.bend_total_max),
        mark(f"N5:{name}", f"the bend ratio is below {st.bend_ratio_max}", lab["bend_ratio"]["value"],
             lab["bend_ratio"]["value"] < st.bend_ratio_max),
        mark(f"N6:{name}", f"the ceiling's realised curved gain is between {plo} and {phi} of its predicted gain",
             predicted, plo <= predicted <= phi),
        mark(f"F1:{name}", f"falsifier: the ceiling gains more than {hi} of local R^2 on the label",
             ceiling["total"]["value"], ceiling["total"]["value"] > hi, kind="falsifier"),
        mark(f"F2:{name}", "falsifier: the bend refit's curved gain is at least the ceiling's", share, share >= 1.0,
             kind="falsifier"),
    ]  # fmt: skip
    return {"label_minus_twin": diff, "optimal_capture_vs_r1": {"this_run": cap, "stage_r1": r1_capture}}, marks


TARGET_AXIS = {
    "sse": 3,
    "sst": 1,
    "gain": 4,
    "HH": 1,
    "N": 3,
    "KK": 3,
    "unread": 3,
    "curved": 1,
    "bend_vs_unread": 3,
    "arg": 3,
}
"""The target axis of each per-anchor array of ``anchor_arms`` once stacked over anchors."""


def pool_targets(sums: Dict[str, np.ndarray], groups: Dict[str, List[int]]) -> Dict[str, np.ndarray]:
    """The per-anchor sums with each group's targets summed into one column, in the order of ``groups``. Every pooled
    statistic of a group is a ratio of sums over its targets, so the pooled arrays reproduce it; the record keeps
    these and not the per-target arrays. Arrays without a target axis are kept as they are; the per-target local R^2
    and variance are dropped."""
    out = {k: v for k, v in sums.items() if k not in TARGET_AXIS and k not in ("local_r2", "local_variance")}
    for key, axis in TARGET_AXIS.items():
        out[key] = np.stack([np.take(sums[key], cols, axis=axis).sum(axis=axis) for cols in groups.values()], axis=axis)
    return out
