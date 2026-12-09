"""Appendix D and Table tab:qm9: the bend correction on QM9 (MoLFormer-XL) next to ViT-B.

Per-label summaries from curvature-experiment/results/qm9-local-probes/compare.py (the code that writes TABLE.md's
side-by-side table), on the committed records of stage R1 and the local probes, QM9 and ViT-B. The data-side check
from the gate rows (normal_coordinate_shares, held out); the linear parts' unread share from targets.linear_part; the
intrinsic dimension from the QM9 encoder battery's sidecar.

"""
import numpy as np
from _lib import CE, load_module, num, of_kind, rng


QM = CE / "qm9-local-probes"
LP = CE / "local-probes" / "records"
KEYS = ("curved_share", "unread", "ceiling_gain", "bend_gain", "r1_capture", "bend_curved", "bend_off_chart")


def intrinsic_dim():
    """d_ID of molformer_xl as the committed QM9_REPORT.md prints it (the battery's records are not in this
    repository)."""
    for line in (CE / "qm9" / "QM9_REPORT.md").read_text().splitlines():
        if line.startswith("| molformer_xl |"):
            return "d_ID = " + line.split("|")[4].strip()
    raise ValueError("molformer_xl row missing from QM9_REPORT.md")


def values():
    cmp = load_module(QM / "compare.py", "compare")
    q, v = cmp.load(QM / "records", cmp.QM9_STEM), cmp.load_vitb()
    out = [(f"{name}.{key}", rng(s[key] for s in d.values())) for key in KEYS for name, d in (("qm9", q), ("vitb", v))]
    err = {lab: s["bend_gain"] / (1 - s["local_r2"]) for lab, s in q.items()}
    q_curved, v_curved = [s["curved_share"] for s in q.values()], [s["curved_share"] for s in v.values()]
    q_unread, v_unread = [s["unread"] for s in q.values()], [s["unread"] for s in v.values()]
    paired = [a / b for a, b in zip(sorted(q_unread), sorted(v_unread))]
    out += [
        ("qm9.error_removed", rng(e for lab, e in err.items() if lab != "mu")),
        ("qm9.error_removed.mu", num(err["mu"])),
        ("qm9.local_r2.mu", num(q["mu"]["local_r2"])),
        ("qm9.local_r2.others", rng(s["local_r2"] for lab, s in q.items() if lab != "mu")),
        ("qm9.curved_ratio", f"median QM9 over median ViT-B {num(np.median(q_curved) / np.median(v_curved))}"),
        ("qm9.unread_ratio", "rank-paired " + rng(paired) + f"; medians {num(np.median(q_unread) / np.median(v_unread))}"),
        ("qm9.bend_curved_share", rng(s["bend_curved"] / s["bend_gain"] for s in q.values())),
        ("qm9.curved_over_ceiling", rng(s["bend_curved"] / s["ceiling_curved"] for s in q.values())),
        ("vitb.curved_over_ceiling", rng(s["bend_curved"] / s["ceiling_curved"] for s in v.values())),
    ]
    for name, path in (("qm9", QM / "records" / "local_probes_molformer_xl_d16.jsonl"),
                       ("vitb", LP / "local_probes_vit_base_d16.jsonl")):
        a, b = [], []
        for r in of_kind(path, "label"):
            T = r["targets"]["label"]["tuned"]
            unread = T["label_curved_share"]["value"] * T["unread_share"]["level"]["value"]
            a.append(T["predicted_gain"]["quad"]["value"] / unread)
            b.append(r["targets"]["linear_part"]["tuned"]["unread_share"]["optimal"]["value"])
        out += [(f"{name}.predicted_over_unread", rng(a)), (f"{name}.linear_unread", rng(b))]
    for name, path in (("qm9", QM / "records" / "local_probes_molformer_xl_d16_gate.jsonl"),
                       ("vitb", LP / "local_probes_vit_base_d16_gate.jsonl")):
        g = of_kind(path, "gate")[0]["normal_coordinate_shares"]
        h = [band["decoder_height_heldout"] for band in g.values()]
        quad = [band["chart_quadratic_heldout"] for band in g.values()]
        out += [
            (f"{name}.height_heldout", rng(h)),
            (f"{name}.chart_quadratic_heldout", rng(quad)),
            (f"{name}.height_above_quadratic", f"{sum(x > y for x, y in zip(h, quad))} of {len(h)} bands"),
        ]
    return out + [("qm9.intrinsic_dim", intrinsic_dim())]
