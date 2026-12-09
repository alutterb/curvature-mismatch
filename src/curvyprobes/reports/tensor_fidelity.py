"""Tensor fidelity report: records -> REPORT.md + fig_tensor_fidelity.png.

Moved from runners/10_tensor_fidelity_report.py (P3 step 10), whose usage lines still apply; the constants come from
config/tensor_fidelity.py, so the report needs no torch.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.config.tensor_fidelity import LAMBDAS, MISMATCH_RHO_PASS, TENSOR_COS_PASS, TENSORS, label_name
from curvyprobes.storage.paths import experiment_root


DEFAULT_OUT = experiment_root() / "results" / "tensor-fidelity"
KEY = ("mode", "n", "noise_frac", "seed", "label")
LABELS = ["lin", "nonlin"] + [label_name(lam) for lam in LAMBDAS]
NI = "n/i"
"""Not interpretable: lam0's true mismatch is a ridge-shrinkage residual (~3% of |hess_y|), so its mismatch cosine and
Spearman compare estimation error with that residual."""

TABLE_HEADER = [
    "| n | noise | label | cos pf_full | cos pf_tan | cos hess_y | cos mismatch | rho mismatch | rho align | p25 cos pf_tan | relerr pf_tan | relerr hess_y | relerr mismatch | var. expl. |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]


def load_rows(paths: List[Path]) -> List[Dict[str, Any]]:
    """Result rows of the records, one per KEY (the later row wins), sorted by the key's strings."""
    rows: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r.get("row") == "result":
                rows[tuple(r[k] for k in KEY)] = r
    return [rows[key] for key in sorted(rows, key=lambda key: tuple(str(v) for v in key))]


def _med(rows: Sequence[Dict[str, Any]], key: str) -> float:
    v = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    return float(np.median(v)) if v else float("nan")


def pass_lines(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The pre-registered pf_full line and the pf_tan line on the noise-free small fixture at its largest n."""
    clean = [r for r in rows if r["mode"] == "small" and r["noise_frac"] == 0.0]
    n = max(r["n"] for r in clean)
    per: Dict[str, Dict[str, Any]] = {}
    for lab in LABELS:
        rs = [r for r in clean if r["n"] == n and r["label"] == lab]
        if not rs:
            continue
        cos, cos_tan = _med(rs, "cos_pf_full_p50"), _med(rs, "cos_pf_tan_p50")
        rho = None if lab == label_name(0.0) else _med(rs, "rho_mismatch")
        ok = cos >= TENSOR_COS_PASS and (rho is None or rho >= MISMATCH_RHO_PASS)
        per[lab] = {
            "cos": cos, "cos_tan": cos_tan, "rho": rho, "pass": bool(ok), "pass_tan": bool(cos_tan >= TENSOR_COS_PASS)
        }
    return {
        "n": n, "per_label": per, "pass": bool(per) and all(v["pass"] for v in per.values()),
        "pass_tan": bool(per) and all(v["pass_tan"] for v in per.values()),
    }


def _f(v: Optional[float]) -> str:
    return "--" if v is None or not np.isfinite(v) else f"{v:+.3f}"


def _table(rows: List[Dict[str, Any]], mode: str) -> List[str]:
    rs = [r for r in rows if r["mode"] == mode]
    lines = list(TABLE_HEADER)
    for n in sorted({r["n"] for r in rs}):
        for nz in sorted({r["noise_frac"] for r in rs}):
            for lab in LABELS:
                g = [r for r in rs if r["n"] == n and r["noise_frac"] == nz and r["label"] == lab]
                if not g:
                    continue
                lam0 = lab == label_name(0.0)
                cos = [_f(_med(g, f"cos_{t}_p50")) for t in TENSORS]
                if lam0:
                    cos[3] = NI
                rho = NI if lam0 else _f(_med(g, "rho_mismatch"))
                rel = " | ".join(f"{_med(g, f'relerr_{t}_p50'):.3f}" for t in ("pf_tan", "hess_y", "mismatch"))
                lines.append(f"| {n} | {nz:g} | {lab} | {' | '.join(cos)} | {rho} | {_f(_med(g, 'rho_align'))} | {_f(_med(g, 'cos_pf_tan_p25'))} | {rel} | {_med(g, 'var_explained'):.3f} |")
    return lines


def _full_readout(rows: List[Dict[str, Any]]) -> List[str]:
    full = [r for r in rows if r["mode"] == "full"]
    lines = []
    for nz in sorted({r["noise_frac"] for r in full}):
        g = [r for r in full if r["noise_frac"] == nz]
        tan, rel = [r["cos_pf_tan_p50"] for r in g], [r["relerr_hess_y_p50"] for r in g]
        below = sum(1 for t in tan if t < TENSOR_COS_PASS)
        lines.append(f"- noise {nz:g}: pf_tan cosine {_f(min(tan))} to {_f(max(tan))} (below the {TENSOR_COS_PASS} line for {below} of {len(tan)} labels); relerr hess_y {min(rel):.3f} to {max(rel):.3f}")
    return lines


def write_report(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    """Write out_dir/REPORT.md and out_dir/fig_tensor_fidelity.png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    pl = pass_lines(rows)
    T, M, L0 = TENSOR_COS_PASS, MISMATCH_RHO_PASS, label_name(0.0)
    verdict = {True: "PASS", False: "FAIL"}
    lines = [
        "# Tensor fidelity", "",
        f"Pass lines (fixed in source before any run): noise-free small fixture at n={pl['n']}, per label the median over seeds of the median pf_full cosine >= {T} and mismatch-norm Spearman >= {M} (Spearman not tested for {L0}: its true mismatch is only a ridge-shrinkage residual, about 3% of |hess_y|, so its mismatch columns are marked {NI}).",
        "",
        f"What the pre-registered line can and cannot show: on the unit sphere <w_N, II> = <w_N, II_tan> - (w.x_hat) g, and the radial term -(w.x_hat) g is recovered by any estimate with the right tangent plane (w is shared, x_hat is the data point). It dominates pf_full for most labels, so the pf_full line mostly certifies that trivial part. The informative test of the full contraction is the in-sphere part pf_tan, reported beside it against the same {T} line; that second line was added after review, not pre-registered. Cosines ignore scale: the relerr columns give the magnitude error.",
        "", f"**Pre-registered (pf_full): {verdict[pl['pass']]}**",
        "", f"**In-sphere part (pf_tan, added after review): {verdict[pl['pass_tan']]}**",
        "", "| label | cos pf_full | cos pf_tan | rho mismatch | pre-registered | pf_tan line |", "|---|---|---|---|---|---|",
        *(f"| {lab} | {_f(v['cos'])} | {_f(v['cos_tan'])} | {_f(v['rho'])} | {verdict[v['pass']]} | {verdict[v['pass_tan']]} |" for lab, v in pl["per_label"].items()),
        "", "## Small fixture (d=4, D=64), medians over seeds", "", *_table(rows, "small"),
        "", "## Paper scale (d=16, D=768, n=86,471)", "", "Read-out (not a pass line):", *_full_readout(rows),
        "", *_table(rows, "full"), "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines))

    small = [r for r in rows if r["mode"] == "small"]
    ns = sorted({r["n"] for r in small})
    ncol = max(len(ns), 1)
    fig, axes = plt.subplots(1, ncol, figsize=(3.2 * ncol, 2.8), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        at_n = [r for r in small if r["n"] == n]
        nzs = sorted({r["noise_frac"] for r in at_n})
        for t in TENSORS:
            meds = [_med([r for r in at_n if r["noise_frac"] == nz], f"cos_{t}_p50") for nz in nzs]
            ax.plot(nzs, meds, marker="o", label=t)
        ax.axhline(TENSOR_COS_PASS, color="0.6", lw=0.8, ls="--")
        ax.set_title(f"n={n}", fontsize=9)
        ax.set_xlabel("noise / patch radius")
    axes[0][0].set_ylabel("median tensor cosine")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_tensor_fidelity.png", dpi=150, metadata={"Software": None})
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Command line: records -> REPORT.md + figure."""
    parser = argparse.ArgumentParser(description=str(__doc__).splitlines()[0])
    parser.add_argument("--record-path", nargs="+", required=True)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    if prog is not None:
        parser.prog = prog  # cli.py: --help and argparse errors name the runner file
    args = parser.parse_args(argv)
    rows = load_rows([Path(x) for x in args.record_path])
    write_report(rows, Path(args.out_dir))
    print(f"{len(rows)} result rows -> {args.out_dir}")
