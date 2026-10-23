"""Aggregate the scaling-sweep records into LaTeX tables, figures and a computed report.

Every number in the outputs is read from the records/arrays through `sweep.extract`; missing
encoders/jobs print as `--` and are left out of the report's counts."""

# Moved from curvature-experiment/sweep/aggregate.py (P3 step 11), docstring verbatim (it is the --help description): the
# tables, figures and orchestration; the two reports are curvyprobes.sweep.report.
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, TypeGuard

import numpy as np

from curvyprobes.reports.extract import (  # type: ignore[attr-defined]
    LABELS,
    _ptex,
    cf_summary,
    devices,
    read_rows,
    sign_test,
    split_cells,
    var_explained,
    xfit_cells,
    xfit_hess_cos_p50,
)
from curvyprobes.storage.paths import experiment_root
from curvyprobes.sweep.manifest import DEFAULT_PATH, Encoder, Manifest, load_manifest


if TYPE_CHECKING:
    from types import ModuleType

    from matplotlib.figure import Figure


HERE = experiment_root()


SPLIT_JOBS = ("main_xfit", "seed1", "seed2")


ROBUST_VARIANTS = ("main_xfit", "seed1", "seed2")


MISMATCH, ALIGN = "hess_mismatch_emp", "align_cos_tan"


LAB_TEX = {lab: lab.replace("_", r"\_") for lab in LABELS}


ALPHA = 0.05


# The paper's alignment claim per label (main.tex, cross-encoder paragraph); None = no stated claim.
ALIGN_EXPECT = {"mag_r": "pos_sig", "photo_z": "pos_sig", "stellar_mass": "nonsig", "smooth_fraction": None}


EXPECT_TEXT = {"pos_sig": "positive and significant", "nonsig": "non-significant"}


def cell(v: Optional[Dict[str, Any]]) -> str:
    """As appendix_gen.py's `cell`."""
    if v is None or v.get("partial") is None or v["partial"] != v["partial"]:
        return "--"
    return f"${v['partial']:+.2f}" + ("^{*}" if v["p"] > 0.05 else "") + "$"


def tex_name(name: str) -> str:
    return name.replace("_", r"\_")


def ordered(m: Manifest) -> List[Encoder]:
    fams: List[str] = []
    for e in m.encoders:
        if e.family not in fams:
            fams.append(e.family)
    return [e for f in fams for e in sorted((x for x in m.encoders if x.family == f), key=lambda x: x.params)]


def _ok(v: Optional[Dict[str, Any]]) -> TypeGuard[Dict[str, Any]]:
    return v is not None and v.get("partial") is not None and v["partial"] == v["partial"]


def _staleness(
    mx_rows: List[Dict[str, Any]], cf_rows: List[Dict[str, Any]], rb_rows: List[Dict[str, Any]]
) -> Optional[str]:
    """None when cf and robust read the geometry main_xfit saved; 'not checked' when a sha is missing."""
    fit: Dict[str, Any] = next((r for r in mx_rows if r.get("row") == "fit"), {})
    ref = fit.get("geometry_npz_sha256")
    cf_env: Dict[str, Any] = next((r for r in cf_rows if r.get("row") == "environment"), {})
    rb_env: Dict[str, Any] = next((r for r in rb_rows if r.get("row") == "environment"), {})
    if not ref or not cf_env.get("geometry_sha256") or not rb_env.get("geometry_sha256"):
        return "not checked" if (mx_rows or cf_rows or rb_rows) else None
    bad = [n for n, e in (("cf", cf_env), ("robust", rb_env)) if e.get("geometry_sha256") != ref]
    return (" and ".join(bad) + " geometry sha differs from main_xfit's") if bad else None


class EncData:
    def __init__(
        self,
        enc: Encoder,
        records_dir: Path,
        arrays_dir: Path,
        labels: Sequence[str] = LABELS,
        extra_split: Sequence[str] = (),
    ) -> None:
        self.enc = enc
        self.rows = {
            s: read_rows(records_dir / f"scaling__{enc.name}__{s}.jsonl") for s in SPLIT_JOBS + tuple(extra_split)
        }
        self.robust_rows = read_rows(records_dir / f"scaling__{enc.name}__robust.jsonl")
        cf_rows = read_rows(records_dir / f"scaling__{enc.name}__cf.jsonl")
        self.cf_rows = cf_rows
        self.split = {s: split_cells(r) for s, r in self.rows.items()}
        self.xfit = xfit_cells(self.rows["main_xfit"])
        self.hcos = xfit_hess_cos_p50(self.rows["main_xfit"])
        cf_p, thin_p = arrays_dir / f"scaling__{enc.name}__cf.npz", arrays_dir / f"scaling__{enc.name}__thin.npz"
        self.cf = cf_summary(cf_p, labels=labels) if cf_p.exists() else {}
        self.sign = sign_test(cf_p, thin_p, labels=labels) if cf_p.exists() and thin_p.exists() else {}
        self.has_any = (
            any(self.rows.values())
            or cf_p.exists()
            or thin_p.exists()
            or (records_dir / f"scaling__{enc.name}__cf.jsonl").exists()
        )
        self.complete = (
            all(any(r.get("row") == "result" for r in self.rows[s]) for s in SPLIT_JOBS)
            and any(r.get("row") == "result" for r in self.robust_rows)
            and cf_p.exists()
            and thin_p.exists()
        )
        self.stale = _staleness(self.rows["main_xfit"], cf_rows, self.robust_rows)

    def part(self, variant: str, lab: str, col: str) -> Optional[Dict[str, Any]]:
        return self.split[variant].get((lab, col))

    def robust(self, lab: str, col: str) -> Optional[Tuple[float, float, int, int]]:
        vals = [self.part(v, lab, col) for v in ROBUST_VARIANTS]
        xs = [v["partial"] for v in vals if _ok(v)]
        if not xs or not _ok(vals[0]):
            return None
        s0 = np.sign(vals[0]["partial"])
        flips = sum(1 for v in vals[1:] if _ok(v) and np.sign(v["partial"]) != s0)
        return min(xs), max(xs), flips, len(xs)


# ------------------------------------------------------------------ tables
def _tab_main(data: List[EncData]) -> str:
    devs = sorted({d for x in data for d in devices(x.rows["main_xfit"])})
    dev = ", ".join(devs) if devs else "not recorded"
    head = " & ".join(r"\multicolumn{2}{c}{" + LAB_TEX[l] + "}" for l in LABELS)
    sub = " & ".join("mism. & align." for _ in LABELS)
    out = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "cc" * len(LABELS) + "c}",
        r"\toprule",
        f"encoder & {head} & var.\\ expl. \\\\",
        f" & {sub} & \\\\",
        r"\midrule",
    ]
    for x in data:
        cells = [cell(x.part("main_xfit", l, c)) for l in LABELS for c in (MISMATCH, ALIGN)]
        ve = var_explained(x.rows["main_xfit"])
        out.append(
            tex_name(x.enc.name)
            + " & "
            + " & ".join(cells)
            + " & "
            + (f"{ve:.3f}" if ve is not None else "--")
            + r" \\"
        )
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Encoder scaling: rank-partial Spearman correlations of the mismatch and alignment with local $R^2$ "
        r"under the multi-scale density control; $d=16$, decoder seed 0, device: " + dev + r". "
        r"$^{*}$ Not significant at 0.05; -- no record.}",
        r"\label{tab:scaling_main}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(out)


def _tab_xfit(data: List[EncData]) -> str:
    out = [
        r"\begin{table}[h]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{mismatch, cross-fit} & \multicolumn{2}{c}{alignment, cross-fit} & Hess.\ split cos \\",
        r"encoder & label & fit A/score B & fit B/score A & fit A/score B & fit B/score A & p50 \\",
        r"\midrule",
    ]
    for x in data:
        for lab in LABELS:
            m = x.xfit.get((lab, "hess_mismatch_dec"), {})
            g = x.xfit.get((lab, ALIGN), {})
            hc = x.hcos.get(lab)
            out.append(
                f"{tex_name(x.enc.name) if lab == LABELS[0] else ''} & {LAB_TEX[lab]} & {cell(m.get('fitA_scoreB'))} & "
                f"{cell(m.get('fitB_scoreA'))} & {cell(g.get('fitA_scoreB'))} & {cell(g.get('fitB_scoreA'))} & "
                + (f"{hc:+.2f}" if hc is not None else "--")
                + r" \\"
            )
        out.append(r"\addlinespace[2pt]")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Encoder scaling: cross-fitted mismatch and alignment partials under the multi-scale density control, "
        r"with median split-half tensor cosine for the estimated label Hessian. $^{*}$ Not significant at 0.05.}",
        r"\label{tab:scaling_xfit}",
        r"\end{table}",
        "",
    ]
    return "\n".join(out)


def _tab_cf(data: List[EncData]) -> str:
    out = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{model normal $S$} & \multicolumn{2}{c}{random, $q$-matched} & sign test \\",
        r"encoder & label & help & hurt & $\Delta R^2(+1)$ & $\Delta R^2(-1)$ & $t^{*}$ & help & hurt & $p_{\mathrm{help}}\le$ \\",
        r"\midrule",
    ]
    for x in data:
        for lab in LABELS:
            c = x.cf.get(lab)
            if c is None:
                cells = ["--"] * 7
            else:
                s, r = c["S_model"], c["random_qmatched"]
                cells = [
                    f"{s['help']:.2f}",
                    f"{s['hurt']:.2f}",
                    f"${s['d_r2_plus']:+.3f}$",
                    f"${s['d_r2_minus']:+.3f}$",
                    f"{s['t_star']:.1f}",
                    f"{r['help']:.2f}",
                    f"{r['hurt']:.2f}",
                ]
            st = x.sign.get(lab)
            cells.append(f"${_ptex(st['p_help'])}$" if st and st["n"] and st["p_help"] > 0 else "--")
            out.append(
                f"{tex_name(x.enc.name) if lab == LABELS[0] else ''} & {LAB_TEX[lab]} & " + " & ".join(cells) + r" \\"
            )
        out.append(r"\addlinespace[2pt]")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Encoder scaling: counterfactual normal scaling at $d=16$. Fraction of anchors where $t=1$ beats "
        r"shape-flat (help) and where $t=-1$ is worse (hurt), median $\Delta R^2$ at $t=\pm1$, median $t^{*}$; the same "
        r"for a random in-sphere normal direction rescaled to the same centred amplitude; one-sided sign-test upper bound "
        r"on $p$ for help on a maximal anchor set with pairwise overlap at most 5\% of $k$.}",
        r"\label{tab:scaling_cf}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(out)


def _rob_cells(r: Optional[Tuple[float, float, int, int]]) -> List[str]:
    if r is None:
        return ["--", "--"]
    lo, hi, flips, n = r
    cov = f" ($n={n}$)" if n < len(ROBUST_VARIANTS) else ""
    return [f"$[{lo:+.2f}, {hi:+.2f}]$" + cov, str(flips)]


def _tab_robust(data: List[EncData]) -> str:
    out = [
        r"\begin{table}[h]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{mismatch} & \multicolumn{2}{c}{alignment} \\",
        r"encoder & label & min--max & sign flips & min--max & sign flips \\",
        r"\midrule",
    ]
    for x in data:
        for lab in LABELS:
            cells = _rob_cells(x.robust(lab, MISMATCH)) + _rob_cells(x.robust(lab, ALIGN))
            out.append(
                f"{tex_name(x.enc.name) if lab == LABELS[0] else ''} & {LAB_TEX[lab]} & " + " & ".join(cells) + r" \\"
            )
        out.append(r"\addlinespace[2pt]")
    out += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Encoder scaling: range of the partial over the three decoder fits (seeds 0, 1, 2) and the number of "
        r"fits whose sign differs from seed 0; $(n=\cdot)$ marks a range over fewer than three fits.}",
        r"\label{tab:scaling_robust}",
        r"\end{table}",
        "",
    ]
    return "\n".join(out)


# ------------------------------------------------------------------ figures
def _mpl() -> ModuleType:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "effdim-scaling"
    return plt


def _save(fig: Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out_dir / f"{stem}.png", dpi=150, metadata={"Software": None})


def _family_colors(data: List[EncData]) -> Dict[str, Tuple[float, float, float, float]]:
    plt = _mpl()
    fams: List[str] = []
    for x in data:
        if x.enc.family not in fams:
            fams.append(x.enc.family)
    cmap = plt.get_cmap("tab20")
    return {f: cmap(i % 20) for i, f in enumerate(fams)}


def _fig_partials(data: List[EncData], out_dir: Path) -> None:
    plt = _mpl()
    col = _family_colors(data)
    fig, axes = plt.subplots(2, len(LABELS), figsize=(14, 6), sharex=True)
    for ri, (qn, qc) in enumerate((("mismatch", MISMATCH), ("alignment", ALIGN))):
        for li, lab in enumerate(LABELS):
            ax = axes[ri, li]
            for x in data:
                v = x.part("main_xfit", lab, qc)
                if not _ok(v):
                    continue
                lx = math.log10(x.enc.params)
                ax.scatter(
                    [lx],
                    [v["partial"]],
                    color=col[x.enc.family],
                    s=22,
                    marker="o" if v["p"] <= ALPHA else "x",
                    zorder=3,
                )
                if x.enc.in_paper:
                    ax.scatter([lx], [v["partial"]], facecolors="none", edgecolors="k", s=90, linewidths=1.0, zorder=4)
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_title(f"{qn}: {lab}", fontsize=9)
            if ri == 1:
                ax.set_xlabel("log10(params)")
            if li == 0:
                ax.set_ylabel("partial")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in col.items()]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 8), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out_dir, "fig_scaling_partials")
    plt.close(fig)


def _fig_cf(data: List[EncData], out_dir: Path) -> None:
    plt = _mpl()
    col = _family_colors(data)
    fig, axes = plt.subplots(1, len(LABELS), figsize=(14, 3.6), sharey=True)
    for li, lab in enumerate(LABELS):
        ax = axes[li]
        for x in data:
            c = x.cf.get(lab)
            if c is None:
                continue
            lx = math.log10(x.enc.params)
            ax.scatter([lx], [c["S_model"]["help"]], color=col[x.enc.family], s=22, zorder=3)
            ax.scatter(
                [lx], [c["random_qmatched"]["help"]], facecolors="none", edgecolors=col[x.enc.family], s=22, zorder=3
            )
        ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("log10(params)")
        if li == 0:
            ax.set_ylabel("help fraction (filled: model S; hollow: random)")
    fig.tight_layout()
    _save(fig, out_dir, "fig_scaling_cf")
    plt.close(fig)


def _fig_robust(data: List[EncData], out_dir: Path) -> None:
    plt = _mpl()
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(max(8, 0.35 * len(data)), 4))
    for i, x in enumerate(data):
        for li, lab in enumerate(LABELS):
            r = x.robust(lab, MISMATCH)
            if r is None:
                continue
            xp = i + (li - 1.5) * 0.18
            ax.vlines(xp, r[0], r[1], color=cmap(li), lw=2.5)
    for li, lab in enumerate(LABELS):
        ax.plot([], [], color=cmap(li), lw=2.5, label=lab)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([x.enc.name for x in data], rotation=90, fontsize=6)
    ax.set_ylabel("mismatch partial, min-max over variants")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, out_dir, "fig_scaling_robust")
    plt.close(fig)


def aggregate_molecules(
    manifest: Manifest,
    records_dir: Path,
    arrays_dir: Path,
    out_dir: Path,
    d_file: Path,
    timing_dir: Optional[Path] = None,
    id_synthetic: Optional[Path] = None,
    duplicates: Optional[Path] = None,
) -> None:
    from curvyprobes.sweep.report import MOL_EXTRA_SPLIT, QM9_REPORT, _report_molecules, read_timing

    records_dir, arrays_dir, out_dir = Path(records_dir), Path(arrays_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = tuple(manifest.labels)  # type: ignore[arg-type]
    raw = Path(d_file).read_bytes()
    d_info, d_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    data = [EncData(e, records_dir, arrays_dir, labels=labels, extra_split=MOL_EXTRA_SPLIT) for e in ordered(manifest)]
    timing: Dict[str, Dict[str, Any]] = {}
    if timing_dir is not None and Path(timing_dir).exists():
        for p in sorted(Path(timing_dir).glob("*.json")):
            t = read_timing(p)
            if t is not None:
                timing[p.stem] = t
    synth = (
        json.loads(Path(id_synthetic).read_text()) if id_synthetic is not None and Path(id_synthetic).exists() else None
    )
    dups = json.loads(Path(duplicates).read_text()) if duplicates is not None and Path(duplicates).exists() else None
    (out_dir / QM9_REPORT).write_text(_report_molecules(data, labels, d_info, d_sha, synth, timing, dups))


def aggregate(
    manifest: Manifest,
    records_dir: Path,
    arrays_dir: Path,
    out_dir: Path,
    encoders: Optional[List[str]] = None,
    published_dir: Optional[Path] = None,
) -> None:
    from curvyprobes.sweep.report import _report

    records_dir, arrays_dir, out_dir = Path(records_dir), Path(arrays_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    encs = [e for e in ordered(manifest) if encoders is None or e.name in set(encoders)]
    data = [EncData(e, records_dir, arrays_dir) for e in encs]
    (out_dir / "tab_scaling_main.tex").write_text(_tab_main(data))
    (out_dir / "tab_scaling_xfit.tex").write_text(_tab_xfit(data))
    (out_dir / "tab_scaling_cf.tex").write_text(_tab_cf(data))
    (out_dir / "tab_scaling_robust.tex").write_text(_tab_robust(data))
    _fig_partials(data, out_dir)
    _fig_cf(data, out_dir)
    _fig_robust(data, out_dir)
    (out_dir / "SCALING_REPORT.md").write_text(_report(data, len(encs), published_dir))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--records", type=Path, default=None)
    ap.add_argument("--arrays", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--encoders", type=lambda s: [t for t in s.split(",") if t], default=None)
    ap.add_argument("--published-dir", type=Path, default=None)
    ap.add_argument("--timing-dir", type=Path, default=None)
    ap.add_argument("--d-file", type=Path, default=HERE / "data" / "qm9" / "molecules_d.json")
    ap.add_argument("--id-synthetic", type=Path, default=HERE / "data" / "qm9" / "id_synthetic.json")
    ap.add_argument("--duplicates", type=Path, default=HERE / "data" / "qm9" / "embedding_duplicates.json")
    a = ap.parse_args()
    m = load_manifest(a.manifest)
    sub = "scaling" if m.labels is None else "qm9"
    records = a.records or HERE / ".cache" / sub / "records"
    arrays = a.arrays or HERE / ".cache" / sub / "arrays"
    out = a.out or HERE / "results" / sub
    if m.labels is None:
        aggregate(m, records, arrays, out, encoders=a.encoders, published_dir=a.published_dir)
    else:
        aggregate_molecules(
            m,
            records,
            arrays,
            out,
            a.d_file,
            timing_dir=a.timing_dir or HERE / ".cache" / "qm9" / "timing",
            id_synthetic=a.id_synthetic,
            duplicates=a.duplicates,
        )
