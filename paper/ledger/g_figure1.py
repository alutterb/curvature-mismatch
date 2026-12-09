"""Figure 1, its caption and Section 5's geometry controls, from curvature-experiment/results/geom-control/records/.

Each control keeps the fitted w_S and scores the anchor's neighbours with one of four quadratics rescaled to the own
form's centred amplitude |q_c|. Per cell (encoder, label, probe) the share of anchors where keeping the quadratic beats
removing it is `help` (t* > 1/2); t* = <r0, q_c> / |q_c|^2 per anchor from the arrays `<label>:ctl:<form>:{eq,qq}`.
The figure's script (paper/latex/figures/make_fig_tstar_by_bending.py) draws the same arrays.

"""
import inspect

import numpy as np
from _lib import CE, ENCS, LABELS, env, num, of_kind, rng

from curvyprobes.experiments import normal_scaling_controls


GEOM = CE / "geom-control" / "records"
FORMS = ("S_model", "shuffle", "rot_tangent", "rot_normal")
PENALTIES = {"100": "alpha100", "star": "alphastar"}
BINS = np.linspace(-1.5, 3.5, 51)  # the figure's histogram bins


def values():
    out, envs = [], []  # envs: the environment rows of the runs, both probes
    for key, pen in PENALTIES.items():
        helps, tstars = {f: [] for f in FORMS}, {f: [] for f in FORMS}
        for enc in ENCS:
            stem = GEOM / f"09_physics_normal_scaling_controls_{pen}_{enc}_d16"
            z = np.load(stem.with_suffix(".npz"))
            ctl = {r["label"]: r for r in of_kind(stem.with_suffix(".jsonl"), "control")}
            envs.append(env(stem.with_suffix(".jsonl")))
            for lab in LABELS:
                for f in FORMS:
                    t = z[f"{lab}:ctl:{f}:eq"] / z[f"{lab}:ctl:{f}:qq"]
                    t = t[np.isfinite(t)]
                    help_ = ctl[lab]["variants"][f]["help"]
                    assert abs(np.mean(t > 0.5) - help_) < 1e-12, (pen, enc, lab, f)
                    helps[f].append(help_)
                    tstars[f].append(t)
        out += [(f"fig.help.{f}.{key}", rng(helps[f])) for f in FORMS]
        below = sum(a <= b for a, b in zip(helps["rot_tangent"], helps["rot_normal"]))
        out.append((f"fig.rotated_vs_random.{key}",
                    f"rotated {rng(helps['rot_tangent'])}, random {rng(helps['rot_normal'])}; "
                    f"rotated at or below random in {below} of {len(helps['rot_tangent'])} cells"))
        if key == "star":
            for f in FORMS:
                t = np.concatenate(tstars[f])
                i = np.argmax(np.histogram(np.clip(t, BINS[0] + 1e-9, BINS[-1] - 1e-9), bins=BINS)[0])
                out.append((f"fig.peak.{f}", f"histogram peak in [{BINS[i]:.1f}, {BINS[i + 1]:.1f}); "
                                             f"median t* {num(np.median(t))} over {t.size} anchors"))
    assert "rescaled to S_model's centred amplitude" in inspect.getdoc(normal_scaling_controls).replace("\n", " ")
    ds, labels = sorted({e["d"] for e in envs}), sorted({tuple(e["labels"]) for e in envs})
    overlap = max({e["controls"]["partner_overlap_max"] for e in envs})
    return out + [
        ("fig.forms", f"{len(FORMS)} quadratics ({', '.join(FORMS)}), each rescaled to S_model's centred "
                      "amplitude |q_c| (normal_scaling_controls.matched)"),
        ("fig.runs", f"{len(ENCS)} encoders at d = {', '.join(map(str, ds))}; {len(labels[0])} labels; "
                     f"{len(envs)} runs (both probes)"),
        ("fig.partner_overlap", f"distant anchor's neighbourhood overlap at most {overlap:g} of k "
                                f"in {len(envs)} of {len(envs)} runs"),
    ]
