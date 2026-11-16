"""Appendix C, Table tab:qm9 and the response page: the bend correction on QM9 (MoLFormer-XL) next to ViT-B.

Per-label summaries from curvature-experiment/results/qm9-local-probes/compare.py (the code that writes TABLE.md's
side-by-side table), on the committed records of stage R1 and the local probes, QM9 and ViT-B. The data-side check
from the gate rows (normal_coordinate_shares, held out); the linear parts' unread share from targets.linear_part; the
intrinsic dimension from the QM9 encoder battery's sidecar.
"""
import numpy as np
from _lib import CE, jsonl, load_module, num, rng

QM = CE / "qm9-local-probes"
PRINTED_18_TO_22 = (0.175, 0.225)  # shares that print as 18 to 22%, counted for the response page's "three of four"
LP = CE / "local-probes" / "records"


def _rows(path):
    return [r for r in jsonl(path) if r.get("row") == "label"]


def _extra(path):
    """Per label: predicted ceiling gain over unread curvature, the linear part's unread share."""
    out = {}
    for r in _rows(path):
        T = r["targets"]["label"]["tuned"]
        unread = T["label_curved_share"]["value"] * T["unread_share"]["level"]["value"]
        out[r["label"]] = (T["predicted_gain"]["quad"]["value"] / unread,
                           r["targets"]["linear_part"]["tuned"]["unread_share"]["optimal"]["value"])
    return out


def _normal_shares(path):
    g = next(r for r in jsonl(path) if r.get("row") == "gate")["normal_coordinate_shares"]
    return ([b["decoder_height_heldout"] for b in g.values()], [b["chart_quadratic_heldout"] for b in g.values()])


def values():
    cmp = load_module(QM / "compare.py", "compare")
    q, v = cmp.load(QM / "records", cmp.QM9_STEM), cmp.load_vitb()
    out = []
    for key in ("curved_share", "unread", "ceiling_gain", "bend_gain", "r1_capture", "bend_curved", "bend_off_chart"):
        out += [(f"qm9.{key}", rng(s[key] for s in q.values())), (f"vitb.{key}", rng(s[key] for s in v.values()))]
    err = {lab: s["bend_gain"] / (1 - s["local_r2"]) for lab, s in q.items()}
    out += [("qm9.error_removed", rng(e for lab, e in err.items() if lab != "mu")),
            ("qm9.error_removed.mu", num(err["mu"])),
            ("qm9.error_removed.count", f"{sum(PRINTED_18_TO_22[0] <= e < PRINTED_18_TO_22[1] for e in err.values())} of {len(err)}"),
            ("qm9.local_r2.mu", num(q["mu"]["local_r2"])),
            ("qm9.local_r2.others", rng(s["local_r2"] for lab, s in q.items() if lab != "mu")),
            ("qm9.curved_ratio", f"median QM9 over median ViT-B {num(np.median([s['curved_share'] for s in q.values()]) / np.median([s['curved_share'] for s in v.values()]))}"),
            ("qm9.unread_ratio", "rank-paired " + rng(a / b for a, b in zip(sorted(s["unread"] for s in q.values()),
                                                                          sorted(s["unread"] for s in v.values())))
             + f"; medians {num(np.median([s['unread'] for s in q.values()]) / np.median([s['unread'] for s in v.values()]))}"),
            ("qm9.bend_curved_share", rng(s["bend_curved"] / s["bend_gain"] for s in q.values())),
            ("qm9.curved_over_ceiling", rng(s["bend_curved"] / s["ceiling_curved"] for s in q.values())),
            ("vitb.curved_over_ceiling", rng(s["bend_curved"] / s["ceiling_curved"] for s in v.values()))]
    for name, path in (("qm9", QM / "records" / "local_probes_molformer_xl_d16.jsonl"),
                       ("vitb", LP / "local_probes_vit_base_d16.jsonl")):
        e = _extra(path)
        out += [(f"{name}.predicted_over_unread", rng(a for a, _ in e.values())),
                (f"{name}.linear_unread", rng(b for _, b in e.values()))]
    for name, path in (("qm9", QM / "records" / "local_probes_molformer_xl_d16_gate.jsonl"),
                       ("vitb", LP / "local_probes_vit_base_d16_gate.jsonl")):
        h, quad = _normal_shares(path)
        out += [(f"{name}.height_heldout", rng(h)), (f"{name}.chart_quadratic_heldout", rng(quad)),
                (f"{name}.height_above_quadratic", f"{sum(a > b for a, b in zip(h, quad))} of {len(h)} bands")]
    out.append(("qm9.intrinsic_dim", _intrinsic()))
    return out


def _intrinsic():
    """d_ID of molformer_xl as the committed QM9_REPORT.md prints it (the battery's records are not in this
    repository)."""
    for line in (CE / "qm9" / "QM9_REPORT.md").read_text().splitlines():
        if line.startswith("| molformer_xl |"):
            return "d_ID = " + line.split("|")[4].strip()
    raise ValueError("molformer_xl row missing from QM9_REPORT.md")
