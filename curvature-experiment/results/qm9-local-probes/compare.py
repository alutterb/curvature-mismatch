"""QM9 against ViT-B: the side-by-side numbers of each label, and the pre-registered statements Q1 to Q8
(PREREGISTRATION.md, section 6.1), from the committed records of stage R1 and the local probes alone. The ViT-B
values are read from ViT-B's records, never typed; the thresholds are the pre-registration's.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


RESULTS = Path(__file__).resolve().parents[1]
QM9_RECORDS = Path(__file__).resolve().parent / "records"
QM9_STEM = "molformer_xl_d16"
VITB = {"local_probes": RESULTS / "local-probes" / "records", "real_r1": RESULTS / "real-r1" / "records", "stem": "vit_base_d16"}

# the thresholds of section 6.1, each ViT-B's value as committed when the pre-registration was written
CURVED_MAX = 0.085  # ViT-B's largest curved share of held-out variance
UNREAD_MEDIAN = 0.0083  # ViT-B's median unread curvature in variance units
CEILING_MAX = 0.0039  # ViT-B's largest ceiling gain
CEILING_CAP = 0.03
BEND_MAX = 0.0095  # ViT-B's largest bend refit gain
CAPTURE_MAX = 0.64  # ViT-B's largest stage R1 capture at the tuned penalty
R2_MIN, R2_MAX = 0.64, 0.68  # ViT-B's smallest and largest out-of-fold R^2 at alpha*
MOST = 3  # "most" of the four labels


def rows_of(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def summary(lp_rows: List[Dict[str, Any]], r1_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Per label, at the tuned penalty: out-of-fold R^2 and alpha*, the optimal probe's local R^2, the curved share of
    held-out variance, the unread curvature in variance units (curved share times level's unread share), each refit's
    gain over level (total and curved) and its twins' (pooled), stage R1's capture of the label and of its twin."""
    r1 = {r["label"]: r for r in r1_rows if r.get("row") == "label"}
    out: Dict[str, Dict[str, float]] = {}
    for row in (r for r in lp_rows if r.get("row") == "label"):
        T = row["targets"]["label"]["tuned"]
        curved = T["label_curved_share"]["value"]
        s = {
            "alpha_star": row["alpha_star"],
            "oof_r2": row["oof_r2_tuned"],
            "local_r2": T["local_r2"]["optimal"]["value"],
            "curved_share": curved,
            "unread": curved * T["unread_share"]["level"]["value"],
        }
        for refit, name in (("bend", "bend"), ("sheet", "sheet"), ("quad", "ceiling")):
            s[f"{name}_gain"] = T["gain"][refit]["total"]["value"]
            s[f"{name}_curved"] = T["gain"][refit]["curved"]["value"]
            s[f"{name}_off_chart"] = T["gain"][refit]["off_chart"]["value"]
            s[f"{name}_twins"] = row["label_minus_twin"][refit]["twin"]
        tuned = r1[row["label"]]["penalties"]["tuned"]
        s["r1_capture"] = tuned["label"]["capture"]["value"][-1]
        s["r1_twin_capture"] = tuned["twin"]["capture"]["value"][-1]
        out[row["label"]] = s
    return out


def load(records: Path, stem: str, r1_records: Optional[Path] = None) -> Dict[str, Dict[str, float]]:
    return summary(
        rows_of(records / f"local_probes_{stem}.jsonl"), rows_of((r1_records or records) / f"real_r1_{stem}.jsonl")
    )


def load_vitb() -> Dict[str, Dict[str, float]]:
    return load(VITB["local_probes"], VITB["stem"], VITB["real_r1"])


def _count(qm9: Dict[str, Dict[str, float]], test) -> int:
    return int(sum(bool(test(s)) for s in qm9.values()))


def q_marks(qm9: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
    """Q1 to Q8 of section 6.1 on the QM9 summary: id, statement, the per-label values, result held or failed."""
    def most(qid, statement, key, test):
        values = [s[key] for s in qm9.values()]
        return {"id": qid, "statement": statement, "value": values,
                "result": "held" if _count(qm9, test) >= MOST else "failed"}  # fmt: skip

    marks = [
        most("Q1", f"the label's curved share of held-out variance exceeds {CURVED_MAX} for most labels",
             "curved_share", lambda s: s["curved_share"] > CURVED_MAX),
        most("Q2", f"unread curvature in variance units exceeds {UNREAD_MEDIAN} for most labels",
             "unread", lambda s: s["unread"] > UNREAD_MEDIAN),
        most("Q3", f"the ceiling's gain exceeds {CEILING_MAX} for most labels",
             "ceiling_gain", lambda s: s["ceiling_gain"] > CEILING_MAX),
        {"id": "Q4", "statement": f"the ceiling's gain is below {CEILING_CAP} of local R^2 for every label",
         "value": [s["ceiling_gain"] for s in qm9.values()],
         "result": "held" if all(s["ceiling_gain"] < CEILING_CAP for s in qm9.values()) else "failed"},
        most("Q5", f"the bend refit's total gain exceeds {BEND_MAX} for most labels",
             "bend_gain", lambda s: s["bend_gain"] > BEND_MAX),
        {"id": "Q6", "statement": "the sheet refit's curved gain is below half the ceiling's for most labels",
         "value": [s["sheet_curved"] / s["ceiling_curved"] if s["ceiling_curved"] else float("nan") for s in qm9.values()],
         "result": "held" if _count(qm9, lambda s: s["sheet_curved"] < 0.5 * s["ceiling_curved"]) >= MOST else "failed"},
        most("Q7", f"stage R1's capture of the label at the tuned penalty exceeds {CAPTURE_MAX} for most labels",
             "r1_capture", lambda s: s["r1_capture"] > CAPTURE_MAX),
    ]  # fmt: skip
    r2 = {name: s["oof_r2"] for name, s in qm9.items()}
    held = r2.get("mu", np.inf) < R2_MIN and all(r2.get(n, -np.inf) > R2_MAX for n in ("gap", "alpha", "cv"))
    marks.append(
        {"id": "Q8", "statement": f"the out-of-fold R^2 at alpha* is below {R2_MIN} for mu and above {R2_MAX} for gap, alpha and cv",
         "value": list(r2.values()), "result": "held" if held else "failed"}  # fmt: skip
    )
    return marks


SIDE_BY_SIDE = (
    ("alpha_star", "α\\*", 3),
    ("oof_r2", "out-of-fold R² at α\\*", 3),
    ("local_r2", "optimal probe's local R²", 3),
    ("r1_capture", "stage R1 capture, label", 3),
    ("r1_twin_capture", "stage R1 capture, twin", 3),
    ("curved_share", "curved share of held-out variance", 4),
    ("unread", "unread curvature, variance units", 4),
    ("ceiling_gain", "ceiling gain", 4),
    ("sheet_gain", "sheet refit gain", 4),
    ("bend_gain", "bend refit gain", 4),
    ("bend_curved", "bend refit gain, curved part", 4),
    ("bend_off_chart", "bend refit gain, off-chart part", 4),
    ("ceiling_curved", "ceiling gain, curved part", 4),
    ("sheet_curved", "sheet refit gain, curved part", 4),
    ("ceiling_twins", "ceiling gain on the twins", 4),
    ("bend_twins", "bend refit gain on the twins", 4),
)
