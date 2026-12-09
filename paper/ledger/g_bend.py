"""Section 5 and the abstract: the bend correction on ViT-B (d = 16, tuned probe).

From curvature-experiment/results/local-probes/records/: the held-out gain in local R^2 of the bend refit over the
optimal probe (`local_probes_vit_base_d16.jsonl`, targets.label.tuned.gain.bend, total and curved part), and the
owner's test H3, the rank-partial Spearman of the curved gain against the alignment
(`local_probes_owner_test_vit_base_d16.jsonl`, marks H3:<label>: value[0] the partial, value[1] its p, value[2:4] the
interval).

"""
from _lib import CE, LABELS, of_kind, rng


LP = CE / "local-probes" / "records"


def values():
    rows = {r["label"]: r for r in of_kind(LP / "local_probes_vit_base_d16.jsonl", "label")}
    g = {lab: rows[lab]["targets"]["label"]["tuned"]["gain"]["bend"] for lab in LABELS}
    tot, cur = ({lab: g[lab][part]["value"] for lab in LABELS} for part in ("total", "curved"))
    marks = {r["id"].split(":", 1)[1]: r for r in of_kind(LP / "local_probes_owner_test_vit_base_d16.jsonl", "mark")
             if r["id"].startswith("H3:")}
    held = [lab for lab in LABELS if marks[lab]["result"] == "held"]
    partials = "; ".join(f"{lab} {marks[lab]['value'][0]:+.6f} ({marks[lab]['result']})" for lab in LABELS)
    return [
        ("bend.gain", rng(tot.values())),
        ("bend.curved", rng(cur.values())),
        ("bend.curved_share", rng(cur[lab] / tot[lab] for lab in LABELS)),
        ("bend.h3.partials", partials),
        ("bend.h3.held", rng(marks[lab]["value"][0] for lab in held) + f" for {len(held)} of {len(LABELS)} labels"),
    ]
