"""Figure 1, its caption and Section 5's geometry controls, from curvature-experiment/results/geom-control/records/.

Each control keeps the fitted w_S and scores the anchor's neighbours with one of four quadratics rescaled to the own
form's centred amplitude |q_c|. Per cell (encoder, label, probe) the share of anchors where keeping the quadratic beats
removing it is `help` (t* > 1/2); t* = <r0, q_c> / |q_c|^2 per anchor from the arrays `<label>:ctl:<form>:{eq,qq}`.
The figure's script (paper/latex/figures/make_fig_tstar_by_bending.py) draws the same arrays.
"""
import inspect

import numpy as np
from _lib import CE, ENCS, LABELS, jsonl, num, rng

from curvyprobes.experiments import normal_scaling_controls

GEOM = CE / "geom-control" / "records"
FORMS = ("S_model", "shuffle", "rot_tangent", "rot_normal")
PENS = {"100": "alpha100", "star": "alphastar"}
BINS = np.linspace(-1.5, 3.5, 51)  # the figure's histogram bins


def _run(pen, enc):
    stem = GEOM / f"09_physics_normal_scaling_controls_{pen}_{enc}_d16"
    rows = jsonl(f"{stem}.jsonl")
    return np.load(f"{stem}.npz"), {r["label"]: r for r in rows if r.get("row") == "control"}, \
        next(r for r in rows if r.get("row") == "environment")


def values():
    out, envs = [], []
    for key, pen in PENS.items():
        help_, ts = {f: [] for f in FORMS}, {f: [] for f in FORMS}
        for enc in ENCS:
            z, rows, env = _run(pen, enc)
            envs.append(env)
            for lab in LABELS:
                for f in FORMS:
                    t = z[f"{lab}:ctl:{f}:eq"] / z[f"{lab}:ctl:{f}:qq"]
                    t = t[np.isfinite(t)]
                    assert abs(np.mean(t > 0.5) - rows[lab]["variants"][f]["help"]) < 1e-12
                    help_[f].append(rows[lab]["variants"][f]["help"])
                    ts[f].append(t)
        out += [(f"fig.help.{f}.{key}", rng(help_[f])) for f in FORMS]
        below = sum(a <= b for a, b in zip(help_["rot_tangent"], help_["rot_normal"]))
        out.append((f"fig.rotated_vs_random.{key}",
                    f"rotated {rng(help_['rot_tangent'])}, random {rng(help_['rot_normal'])}; rotated at or below "
                    f"random in {below} of {len(help_['rot_normal'])} cells"))
        if key == "star":
            for f in FORMS:
                t = np.concatenate(ts[f])
                h, _ = np.histogram(np.clip(t, BINS[0] + 1e-9, BINS[-1] - 1e-9), bins=BINS)
                i = int(h.argmax())
                out.append((f"fig.peak.{f}", f"histogram peak in [{BINS[i]:.1f}, {BINS[i + 1]:.1f}); median t* "
                                             f"{num(np.median(t))} over {t.size} anchors"))
    assert "rescaled to S_model's centred amplitude" in inspect.getdoc(normal_scaling_controls).replace("\n", " ")
    out.append(("fig.forms", f"{len(FORMS)} quadratics ({', '.join(FORMS)}), each rescaled to S_model's centred "
                             "amplitude |q_c| (normal_scaling_controls.matched)"))
    ds = sorted({e["d"] for e in envs})
    labels = sorted({tuple(e["labels"]) for e in envs})
    out.append(("fig.runs", f"{len(ENCS)} encoders at d = {', '.join(map(str, ds))}; {len(labels[0])} labels; "
                            f"{len(envs)} runs (both probes)"))
    overlap = {e["controls"]["partner_overlap_max"] for e in envs}
    out.append(("fig.partner_overlap", f"distant anchor's neighbourhood overlap at most {max(overlap):g} of k in "
                                       f"{len(envs)} of {len(envs)} runs"))
    return out
