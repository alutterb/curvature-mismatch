"""K2 of the planted-label test: the pooled statistics and the marks, from the per-anchor arrays of planted_k2.py.

The captured share of a probe for one label is pooled over anchors as a ratio of sums, sum <p, c> / sum <c, c>, and a
kind's value is the mean over its draws. The ratio R(kind) divides the global probe's share at alpha* by the local
probe's: how much of what a probe per neighbourhood reads one shared weight keeps. Intervals come from the block
bootstrap over anchors, every draw and every probe sharing a resample; the draws themselves are fixed and shown one
by one. A noisy label's local penalty is selected once, on all anchors, from its own out-of-fold R^2, and is not
selected again inside a resample.

Which scoring a statement reads (pre-registration, section 6.3): the linear and even labels on the full patch, the
statistic the pilot's values came from; the flip labels, and every comparison of flip with even, on the anchor's own
side of the flip boundary.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np

from curvyprobes.experiments.planted_k2 import KINDS, SCORINGS, K2Config
from curvyprobes.experiments.planted_labels import interval, mark


VERSIONS = ("clean", "noisy")


PRIMARY = {"even": "full", "flip": "side", "linear": "full"}


CONTROL_ABOVE = 0.9  # K2-P1


FIXED_BELOW = 0.5  # K2-P2: the share at alpha = 100 over the share at alpha*


EVEN_RATIO = (0.6, 0.85)  # K2-P3


NOISE_MOVES_GLOBAL_BY = 0.03  # K2-N1


def pooled(num: np.ndarray, den: np.ndarray, W: Optional[np.ndarray] = None) -> np.ndarray:
    """Sum of num over sum of den along the leading anchor axis, anchors that are NaN left out; with bootstrap counts
    W (r, b), one value per resample on a new leading axis."""
    den = np.broadcast_to(den, num.shape)
    ok = np.isfinite(num) & np.isfinite(den)
    n0, d0 = np.where(ok, num, 0.0), np.where(ok, den, 0.0)
    if W is None:
        return cast(np.ndarray, n0.sum(0) / d0.sum(0))
    return cast(np.ndarray, np.tensordot(W, n0, axes=(1, 0)) / np.tensordot(W, d0, axes=(1, 0)))


def probe_names(stars: Sequence[float]) -> List[str]:
    """The probes of the share table: the global probe at 100, at each alpha* and near least squares; the local probe
    at 0.01, at 0.316 and at the penalty the label selects."""
    return ["global_100", *[star_name(a) for a in stars], "global_ols", "local_light", "local_heavy", "local_selected"]


def star_name(alpha: float) -> str:
    return f"global_star_{alpha:.3g}"


def _by_label(a: np.ndarray, cfg: K2Config) -> np.ndarray:
    """Split a trailing axis of fitted columns into (version, kind, draw), or of noise-free columns into (kind, draw)."""
    versions = a.shape[-1] // cfg.n_labels
    lead = a.shape[:-1] + ((versions,) if versions > 1 else ())
    return a.reshape(lead + (len(KINDS), cfg.n_draws))


def share_table(
    per: Dict[str, np.ndarray], cfg: K2Config, W: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Pooled captured share (..., scoring, probe, version, kind, draw) in the order of ``probe_names``, and the grid
    index of the local penalty each label selects (scoring, version, kind, draw): the grid value with the highest
    mean over anchors of the local out-of-fold R^2, the smallest winning a tie."""
    den = np.tile(per["den"], (1, 1, per["num_local"].shape[-1] // per["den"].shape[-1]))[:, :, None, :]
    g, loc = pooled(per["num_global"], den, W), pooled(per["num_local"], den, W)
    selected = np.argmax(np.nanmean(per["r2_local"], axis=0), axis=1)
    pick = np.take_along_axis(loc, np.broadcast_to(selected[:, None, :], loc.shape[:-2] + (1, loc.shape[-1])), axis=-2)
    table = np.concatenate([g, loc[..., [cfg.light, cfg.heavy], :], pick], axis=-2)
    return _by_label(table, cfg), _by_label(selected, cfg)


def _stat(P: np.ndarray, R: np.ndarray) -> Dict[str, Any]:
    """One kind's draws under one probe: P (n_draws,) pooled shares, R (r, n_draws) the same per resample."""
    return {"draws": P.tolist(), "mean": float(P.mean()), "interval": list(interval(R.mean(1)))}


def _ratio(Pg: np.ndarray, Pl: np.ndarray, Rg: np.ndarray, Rl: np.ndarray) -> Dict[str, Any]:
    """Global over local: per draw, and R(kind), the mean over draws of one over the mean over draws of the other."""
    return {
        "draws": (Pg / Pl).tolist(),
        "value": float(Pg.mean() / Pl.mean()),
        "interval": list(interval(Rg.mean(1) / Rl.mean(1))),
    }


def k2_summary(
    per: Dict[str, np.ndarray],
    W: np.ndarray,
    stars: Sequence[float],
    variance: np.ndarray,
    target: float,
    cfg: K2Config,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The K2 result row and its marks, from the per-anchor arrays stacked over anchors (leading axis b), the
    bootstrap counts W (r, b), the alpha* values the global probe ran at, and the noise variances."""
    names = probe_names(stars)
    P, selected = share_table(per, cfg)
    R, _ = share_table(per, cfg, W)
    grid = np.asarray(cfg.local_grid)
    mean_r2 = np.nanmean(per["r2_local"], axis=0)  # (scoring, penalty, column)
    r2_selected = _by_label(np.take_along_axis(mean_r2, selected.reshape(len(SCORINGS), 1, -1), axis=1)[:, 0], cfg)
    curved, not_quadratic = _by_label(per["curved"], cfg), _by_label(per["not_quadratic"], cfg)
    r2_flat, r2_local, r2_global = (_by_label(per[k], cfg) for k in ("r2_flat", "r2_local", "r2_global"))
    local = {"clean": names.index("local_light"), "noisy": names.index("local_selected")}

    shares: Dict[str, Any] = {}
    ratios: Dict[str, Any] = {f"{a:.3g}": {} for a in stars}
    chosen: Dict[str, Any] = {}
    descriptors: Dict[str, Any] = {}
    for v, version in enumerate(VERSIONS):
        shares[version], chosen[version] = {}, {}
        for s, scoring in enumerate(SCORINGS):
            shares[version][scoring] = {
                kind: {n: _stat(P[s, p, v, k], R[:, s, p, v, k]) for p, n in enumerate(names)}
                for k, kind in enumerate(KINDS)
            }
            chosen[version][scoring] = {kind: grid[selected[s, v, k]].tolist() for k, kind in enumerate(KINDS)}
            for star in stars:
                g, loc = names.index(star_name(star)), local[version]
                by_kind = {
                    kind: _ratio(P[s, g, v, k], P[s, loc, v, k], R[:, s, g, v, k], R[:, s, loc, v, k])
                    for k, kind in enumerate(KINDS)
                }
                flip, even = (
                    R[:, s, g, v, KINDS.index(name)].mean(1) / R[:, s, loc, v, KINDS.index(name)].mean(1)
                    for name in ("flip", "even")
                )
                by_kind["flip_minus_even"] = {
                    "value": by_kind["flip"]["value"] - by_kind["even"]["value"],
                    "interval": list(interval(flip - even)),
                }
                ratios[f"{star:.3g}"].setdefault(version, {})[scoring] = by_kind
    for s, scoring in enumerate(SCORINGS):
        descriptors[scoring] = {
            kind: {
                "curved": float(np.nanmedian(curved[:, s, k])),
                "not_quadratic": float(np.nanmedian(not_quadratic[:, s, k])),
                "r2_flat": float(np.nanmedian(r2_flat[:, s, 0, k])),
                "r2_local_light": float(np.nanmedian(r2_local[:, s, cfg.light, 0, k])),
                "r2_global": {
                    n: float(np.nanmedian(r2_global[:, s, p, 0, k])) for p, n in enumerate(names[: len(stars) + 2])
                },
                "noisy_r2_local_selected": r2_selected[s, 1, k].tolist(),
            }
            for k, kind in enumerate(KINDS)
        }
    row: Dict[str, Any] = {
        "row": "k2",
        "n_anchors": int(per["den"].shape[0]),
        "n_scored_side": int(np.isfinite(per["den"][:, 1, 0]).sum()),
        "n_whole_patch_on_side": int((per["n_rows"][:, 1] == per["n_rows"][:, 0]).sum()),
        "side_rows_p05_p50_p95": [float(x) for x in np.percentile(per["n_rows"][:, 1], [5, 50, 95])],
        "probes": names,
        "local_grid": grid.tolist(),
        "noise": {
            "target": float(target),
            "variance": {kind: _by_label(variance, cfg)[k].tolist() for k, kind in enumerate(KINDS)},
            "selected_alpha": chosen,
        },
        "shares": shares,
        "ratios": ratios,
        "descriptors": descriptors,
    }
    return row, k2_marks(row, stars, cfg)


def _share(row: Dict[str, Any], version: str, kind: str, probe: str) -> float:
    """A kind's mean captured share under the scoring its statements read."""
    return cast(float, row["shares"][version][PRIMARY[kind]][kind][probe]["mean"])


def k2_marks(row: Dict[str, Any], stars: Sequence[float], cfg: K2Config) -> List[Dict[str, Any]]:
    """K2-P1 to K2-P4, K2-N1 to K2-N3 and the falsifier F2 of the pre-registration, evaluated on the summary. With
    more than one alpha* (an encoder whose labels selected different values) each statement is read at each, its id
    suffixed with the value."""
    marks = []
    kinds = ", ".join(KINDS)
    for star in stars:
        tag = "" if len(stars) == 1 else f"@{star:.3g}"
        g, ratios = star_name(star), row["ratios"][f"{star:.3g}"]
        control = _share(row, "clean", "linear", g)
        statement = (
            f"control: the global probe at alpha* captures more than {CONTROL_ABOVE} of a linear label's curved part"
        )
        marks.append(mark(f"K2-P1{tag}", statement, control, control > CONTROL_ABOVE))
        pairs = [(_share(row, "clean", k, "global_100"), _share(row, "clean", k, g)) for k in KINDS]
        statement = f"for every kind the share at alpha = 100 is below {FIXED_BELOW} of the share at alpha* ({kinds}; value: the ratio)"
        below = all(fixed < FIXED_BELOW * star_share for fixed, star_share in pairs)
        marks.append(mark(f"K2-P2{tag}", statement, [fixed / star_share for fixed, star_share in pairs], below))
        even = ratios["clean"]["full"]["even"]["value"]
        statement = f"even labels, full patch: global alpha* over local is in [{EVEN_RATIO[0]}, {EVEN_RATIO[1]}]"
        marks.append(mark(f"K2-P3{tag}", statement, even, EVEN_RATIO[0] <= even <= EVEN_RATIO[1]))
        for id_, version in (("K2-P4", "clean"), ("K2-N2", "noisy")):
            side = ratios[version]["side"]
            gap = [f - e for f, e in zip(side["flip"]["draws"], side["even"]["draws"])]
            statement = f"{version} labels, own side: global alpha* over local is lower for each flip label than for its even partner (flip minus even, per draw)"
            marks.append(mark(f"{id_}{tag}", statement, gap, all(v < 0 for v in gap)))
        moved = [_share(row, "noisy", k, g) - _share(row, "clean", k, g) for k in KINDS]
        statement = (
            f"noise moves the global share at alpha* by at most {NOISE_MOVES_GLOBAL_BY} for every kind ({kinds})"
        )
        marks.append(mark(f"K2-N1{tag}", statement, moved, all(abs(v) <= NOISE_MOVES_GLOBAL_BY for v in moved)))
        lo, hi = ratios["clean"]["side"]["flip_minus_even"]["interval"]
        statement = "the interval of R(flip) minus R(even), own side, noise-free, includes zero or lies above it"
        marks.append(mark(f"F2{tag}", statement, [lo, hi], hi >= 0.0, kind="falsifier"))
    noisy = row["noise"]["selected_alpha"]["noisy"]
    smallest = min(a for scoring in SCORINGS for kind in KINDS for a in noisy[scoring][kind])
    light = cfg.local_grid[cfg.light]
    statement = f"every noisy label selects a local penalty above {light:g}, under both scorings (smallest selected)"
    marks.append(mark("K2-N3", statement, smallest, smallest > light))
    return marks
