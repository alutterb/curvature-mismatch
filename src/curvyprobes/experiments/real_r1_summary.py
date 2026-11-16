"""Pooled statistics and marks of stage R1, from the per-anchor sums of real_r1_fit.py.

The capture of a view (a band of patterns, the strong band, the weak band or all patterns) is the ratio of two sums
over anchors, sum N / sum HH: the regression coefficient of the probe's curvature on the label's, with the fitting
noise removed by the cross-fit. It factors as alignment / size, with

  alignment = (sum N)^2 / (sum HH * sum KK)   the share of the label's curvature energy that is of the probe's kind
  size      = sum N / sum KK                  how much larger the label's curvature is along the probe's own pattern

A label whose probe reproduces it reads capture 1, alignment 1 and size 1. A label with curvature its probe does not
have reads an alignment below 1, and so a capture below its linear twin's. Intervals are the 2.5 to 97.5 percentiles
of a block bootstrap over anchors; a difference of two captures is resampled with the same blocks for both.

The gate, the predictions and the falsifiers are those of
curvature-experiment/results/real-r1/PREREGISTRATION.md; this module marks them.
"""

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from curvyprobes.experiments.planted_labels import interval, mark
from curvyprobes.experiments.real_r1_fit import R1Config


TWIN_ALL_RANGE = (0.90, 1.10)  # P2: the twin's capture over all patterns at the tuned penalty


TWIN_FLAT_WITHIN = 0.10  # P2: its strong and weak bands differ by at most this


def view_names(cfg: R1Config) -> List[str]:
    """Names of the views, in the order of ``R1Config.views``: each band by its pattern ranks, then strong, weak, all."""
    bands = [str(lo + 1) if hi == lo + 1 else f"{lo + 1}-{hi}" for lo, hi in cfg.bands]
    return [*bands, "strong", "weak", "all"]


def headline_views(n_views: int) -> Tuple[int, int, int]:
    """Positions of the strong band, the weak band and all patterns among the views: the last three, in that order
    (``R1Config.views``)."""
    return n_views - 3, n_views - 2, n_views - 1


def ratio(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """sum num / sum den over anchors for each view, and its bootstrap replicates. num, den (b, v), NaN at an anchor
    that did not enter; W (r, b) block counts. Returns the value (v,) and the replicates (r, v)."""
    num, den = np.nan_to_num(num), np.nan_to_num(den)
    return num.sum(0) / den.sum(0), (W @ num) / (W @ den)


def _stat(value: np.ndarray, reps: np.ndarray) -> Dict[str, List[float]]:
    """A statistic per view with its interval."""
    bounds = np.array([interval(reps[:, j]) for j in range(reps.shape[1])])
    return {"value": value.tolist(), "lo": bounds[:, 0].tolist(), "hi": bounds[:, 1].tolist()}


def _scalar(value: float, reps: np.ndarray) -> Dict[str, float]:
    lo, hi = interval(reps)
    return {"value": float(value), "lo": lo, "hi": hi}


def _factors(N: np.ndarray, HH: np.ndarray, KK: np.ndarray) -> Dict[str, List[float]]:
    """Alignment and size of a capture, per view, from sums over anchors of N, HH, KK (b, v)."""
    n, hh, kk = (np.nan_to_num(x).sum(0) for x in (N, HH, KK))
    return {"alignment": (n * n / (hh * kk)).tolist(), "size": (n / kk).tolist()}


def target_stats(S: Dict[str, np.ndarray], targets: Sequence[int], a: int, W: np.ndarray) -> Dict[str, Any]:
    """Capture, interval and factors at penalty index a, pooled over the given targets. S holds HH (b, t, v) and
    N, KK (a, b, t, v). ``denominator_lo`` is the 2.5th percentile of the pooled denominator sum HH over the size of
    its value: at or below zero the label's curvature energy in that view is not told from zero and the capture
    cannot be read.
    Returns the public entries and, under "_value" and "_reps", the capture and its replicates."""
    N, HH, KK = (x[..., list(targets), :].sum(-2) for x in (S["N"][a], S["HH"], S["KK"][a]))
    value, reps = ratio(N, HH, W)
    hh = np.nan_to_num(HH)
    return {
        "capture": _stat(value, reps),
        **_factors(N, HH, KK),
        "denominator_lo": (np.percentile(W @ hh, 2.5, axis=0) / np.abs(hh.sum(0))).tolist(),
        "_value": value,
        "_reps": reps,
    }


def _public(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def label_row(
    S: Dict[str, np.ndarray], W: np.ndarray, penalties: Sequence[str], cfg: R1Config
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """One label against its twin. The targets of S are, in order: the label, its noise-free linear part, the twin
    draws. Per penalty: the capture of each, the twin pooled over its draws and per draw, label minus twin with its
    paired interval, the contrast of that difference (strong band minus weak band), and each one's strong-minus-weak
    difference. ``twin_draw_minus_others`` is the capture of each twin draw minus that of the other draws pooled: what
    label minus twin looks like for a label that is a twin, one value per draw and view. Returns the record entry and
    the numbers the marks read."""
    i_strong, i_weak, i_all = headline_views(S["HH"].shape[-1])
    twins = range(2, S["HH"].shape[1])
    row: Dict[str, Any] = {"n_anchors_entered": int(np.isfinite(S["HH"][:, 0, 0]).sum()), "penalties": {}}
    read: Dict[str, Dict[str, Any]] = {}

    def bands(x: Dict[str, Any]) -> Dict[str, float]:
        return _scalar(x["_value"][i_strong] - x["_value"][i_weak], x["_reps"][:, i_strong] - x["_reps"][:, i_weak])

    for a, name in enumerate(penalties):
        label, linear, twin = (target_stats(S, t, a, W) for t in ([0], [1], twins))
        N_draws, HH_draws = (np.nan_to_num(x[:, list(twins)]).sum(0) for x in (S["N"][a], S["HH"]))  # (draws, v)
        per_draw = N_draws / HH_draws
        others = (N_draws.sum(0) - N_draws) / (HH_draws.sum(0) - HH_draws)
        diff_reps = label["_reps"] - twin["_reps"]
        diff = _stat(label["_value"] - twin["_value"], diff_reps)
        contrast = _scalar(
            diff["value"][i_strong] - diff["value"][i_weak], diff_reps[:, i_strong] - diff_reps[:, i_weak]
        )
        row["penalties"][name] = {
            "label": _public(label),
            "linear_part": _public(linear),
            "twin": _public(twin),
            "twin_per_draw": per_draw.tolist(),
            "twin_draw_minus_others": (per_draw - others).tolist(),
            "label_minus_twin": diff,
            "contrast_of_difference": contrast,
            "label_strong_minus_weak": bands(label),
            "twin_strong_minus_weak": bands(twin),
        }
        read[name] = {
            "twin_all": float(twin["_value"][i_all]),
            "twin_bands": bands(twin),
            "diff": {k: {s: diff[s][i] for s in ("value", "lo", "hi")} for k, i in (("all", i_all), ("strong", i_strong), ("weak", i_weak))},
            "contrast": contrast,
        }  # fmt: skip
    return row, read


def label_marks(label: str, read: Dict[str, Dict[str, Any]], fixed: str, tuned: str) -> List[Dict[str, Any]]:
    """The pre-registered statements for one label: P1 and F3 on its twin at the fixed penalty, P2 on its twin at the
    tuned penalty, F4 and our two forecasts O1 and O2 on label minus twin at the tuned penalty."""
    rise = read[fixed]["twin_bands"]
    flat = read[tuned]["twin_bands"]
    level = read[tuned]["twin_all"]
    diff = read[tuned]["diff"]
    contrast = read[tuned]["contrast"]
    lo, hi = TWIN_ALL_RANGE
    includes_zero = [d["lo"] <= 0.0 <= d["hi"] for d in diff.values()]
    return [
        mark(
            f"P1:{label}",
            "the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero",
            [rise["value"], rise["lo"], rise["hi"]],
            rise["lo"] > 0.0,
        ),
        mark(
            f"F3:{label}",
            "the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it",
            [rise["lo"], rise["hi"]],
            rise["lo"] <= 0.0,
            kind="falsifier",
        ),
        mark(
            f"P2:{label}",
            f"the twin's capture at the tuned penalty is in [{lo}, {hi}] over all patterns and its strong and weak "
            f"bands differ by at most {TWIN_FLAT_WITHIN}",
            [level, flat["value"]],
            lo <= level <= hi and abs(flat["value"]) <= TWIN_FLAT_WITHIN,
        ),
        mark(
            f"F4:{label}",
            "at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong "
            "band and in the weak band",
            [[d["lo"], d["hi"]] for d in diff.values()],
            all(includes_zero),
            kind="falsifier",
        ),
        mark(
            f"O1:{label}",
            "ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero",
            [diff["all"]["value"], diff["all"]["lo"], diff["all"]["hi"]],
            diff["all"]["hi"] < 0.0,
        ),
        mark(
            f"O2:{label}",
            "ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an "
            "interval above zero",
            [contrast["value"], contrast["lo"], contrast["hi"]],
            contrast["lo"] > 0.0,
        ),
    ]


def gate_row(
    G: Dict[str, np.ndarray], W: np.ndarray, penalties: Sequence[str], families: Sequence[str], cfg: R1Config
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The gate. G holds, for the noise-free linear targets and their noisy copies, HH (kind, family, b, v) and N, KK
    (penalty, kind, family, b, v), kind 0 noise-free and 1 noisy, already summed over a family's directions and
    draws. Returns the record entry (each family and the pool, at each penalty) and the mark: at the last penalty,
    near least squares, pooled over families, the noise-free capture is within ``gate_tol_clean`` of 1 in every view,
    and the noisy capture within ``gate_tol_all`` over all patterns and ``gate_tol_band`` in the strong and the weak
    band."""
    row: Dict[str, Any] = {"row": "gate", "views": view_names(cfg), "penalties": {}}
    pooled: Dict[Tuple[int, int], np.ndarray] = {}
    for a, name in enumerate(penalties):
        entry: Dict[str, Any] = {}
        for kind, kind_name in enumerate(("noise_free", "noisy")):
            groups = [(f, [i]) for i, f in enumerate(families)] + [("pooled", list(range(len(families))))]
            for group, members in groups:
                N, HH, KK = (x[members].sum(0) for x in (G["N"][a, kind], G["HH"][kind], G["KK"][a, kind]))
                value, reps = ratio(N, HH, W)
                entry[f"{kind_name}_{group}"] = {"capture": _stat(value, reps), **_factors(N, HH, KK)}
                if group == "pooled":
                    pooled[(a, kind)] = value
        row["penalties"][name] = entry
    last = len(penalties) - 1
    clean, noisy = pooled[(last, 0)], pooled[(last, 1)]
    i_strong, i_weak, i_all = headline_views(clean.shape[0])
    checks = {
        "noise_free_max_gap": float(np.abs(clean - 1.0).max()),
        "noisy_all": float(noisy[i_all]),
        "noisy_strong": float(noisy[i_strong]),
        "noisy_weak": float(noisy[i_weak]),
    }
    ok = (
        checks["noise_free_max_gap"] <= cfg.gate_tol_clean
        and abs(checks["noisy_all"] - 1.0) <= cfg.gate_tol_all
        and abs(checks["noisy_strong"] - 1.0) <= cfg.gate_tol_band
        and abs(checks["noisy_weak"] - 1.0) <= cfg.gate_tol_band
    )
    statement = (
        f"near least squares, a noise-free linear target reads 1 within {cfg.gate_tol_clean} in every view, and a "
        f"noisy one reads 1 within {cfg.gate_tol_all} over all patterns and within {cfg.gate_tol_band} in the strong "
        "and the weak band"
    )
    row["checks"] = checks
    return row, mark("G", statement, list(checks.values()), ok)
