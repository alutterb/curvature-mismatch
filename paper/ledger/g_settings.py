"""Settings the paper states: sample sizes, encoders, the decoder, the probe, neighbourhoods and the statistics.

Each value is read from the config constant that sets it (src/curvyprobes/config/, the experiment modules) or from the
environment row of a committed record that was run with it.
"""
import inspect
import re

from _lib import ALPHA_STAR, CE, ENCS, LABELS, RECORDS, REPO, jsonl, num  # noqa: I001  (puts paper/generate on the path)
import alpha_star_table_gen as ast_gen
import common
from curvyprobes.config import prereg_stats as ps
from curvyprobes.config.schema import MULTISCALE_KS
from curvyprobes.experiments.real_r1_inputs import QM9_LABELS
from curvyprobes.experiments import review_robustness as rr
from paper_numbers import RUNS


def _env(path):
    return next(r for r in jsonl(path) if r.get("row") == "environment")


def values():
    envs = {enc: _env(RECORDS / f"09_physics_normal_scaling_{enc}_d16.jsonl") for enc in ENCS}
    split = _env(RECORDS / "09_physics_probe_facing_split.jsonl")
    alphas = sorted({round(r["alpha_star"], 4) for enc in ENCS for r in jsonl(ALPHA_STAR / f"12_alpha_select_{enc}.jsonl")
                     if r.get("row") == "result"})
    folds = {len(r["fold_alphas"]) for enc in ENCS for r in jsonl(ALPHA_STAR / f"12_alpha_select_{enc}.jsonl")
             if r.get("row") == "result"}
    (d,) = {v for enc in ENCS[1:] for v in _env(RECORDS / f"09_physics_probe_facing_split_{enc}.jsonl")["d_values"]}
    import pandas as pd

    qm9 = pd.read_parquet(REPO / "curvature-experiment" / "data" / "qm9" / "qm9_molecules.parquet")
    return [
        ("set.n_galaxies", str(sorted({e["n"] for e in envs.values()} | {split["n"]}))),
        ("set.encoders", f"{len(ENCS)}: {', '.join(ENCS)}"),
        ("set.encoders.further", f"{len(ENCS) - 1} besides vit_base: {', '.join(ENCS[1:])}"),
        ("set.fig_runs", _fig_runs()),
        ("set.labels", f"{len(LABELS)}: {', '.join(LABELS)}"),
        ("set.widths", ", ".join(f"{enc} {envs[enc]['in_dim']}" for enc in ENCS)),
        ("set.decoder", f"{len(ps.AE_HIDDEN)} hidden layers {ps.AE_HIDDEN}, activation {ps.AE_ACTIVATION}, "
                        f"fit on {1 - ps.HOLDOUT_FRACTION:.0%} of rows, anchors from {ps.ANCHOR_POOL}"),
        ("set.probe", f"alpha = {ps.ALPHA_RIDGE:g}, {ps.N_OOF_FOLDS} out-of-fold folds"),
        ("set.anchors", f"{ps.N_ANCHORS} anchors, k = {ps.K_NEIGHBOURS}; records: "
                        f"{split['n_anchors']} anchors, k = {split['k']}"),
        ("set.scales", f"{len(MULTISCALE_KS)} scales: {MULTISCALE_KS}"),
        ("set.d", f"d = {d}; split record d_values {split['d_values']}; normal-scaling runs {', '.join(RUNS)}"),
        ("set.directions", f"d(d+1)/2 = {d * (d + 1) // 2} at d = {d}"),
        ("set.alpha_star.values", ", ".join(num(a) for a in alphas)),
        ("set.alpha_star.folds", f"nested {sorted(folds)[0]}-fold, one-standard-error rule (probes/alpha_star.py one_se_alpha)"),
        ("set.seed", f"decoder fit seed {sorted({_env(RECORDS / f'09_physics_probe_facing_split_{e}.jsonl')['fit_seed'] for e in ENCS[1:]})}"),
        ("set.bootstrap", _bootstrap()),
        ("set.blocks", f"{_blocks()} blocks"),
        ("set.claim_bar", f"{_literal(ast_gen.claim_bar, r'k >= (\d+)')} of {len(ENCS)} encoders "
                          "(alpha_star_table_gen.claim_bar)"),
        ("set.qm9", f"{len(qm9)} molecules"),
        ("set.qm9_labels", f"{len(QM9_LABELS)}: {', '.join(QM9_LABELS)}"),
        ("set.qm9_run", _qm9_run()),
        ("set.scope", _scope()),
    ]


def _qm9_run():
    """Seed, d, anchors and neighbours of the QM9 bend correction, from its record's environment row."""
    e = _env(CE / "qm9-local-probes" / "records" / "local_probes_molformer_xl_d16.jsonl")
    dec = next(line.split()[1] for line in (REPO / "curvature-experiment" / "decoders" / "SHA256SUMS").read_text().splitlines()
               if "molformer_xl" in line)  # the decoder's name carries its seed: decoder_molformer_xl_d16_seed<k>.pt
    keys = ("d", "n_anchors", "k")
    return ", ".join(f"{k} = {e[k]}" for k in keys if k in e) + f", decoder seed {re.search(r'seed(\d+)', dec).group(1)}"


def _scope():
    """Encoders and decoders of the two bend-correction runs: the encoder of each record, the committed decoders."""
    runs = {"galaxies": CE / "local-probes" / "records" / "local_probes_vit_base_d16.jsonl",
            "QM9": CE / "qm9-local-probes" / "records" / "local_probes_molformer_xl_d16.jsonl"}
    encs = {k: sorted({r["encoder"] for r in jsonl(p) if r.get("encoder")}) for k, p in runs.items()}
    decs = [line.split()[1] for line in (REPO / "curvature-experiment" / "decoders" / "SHA256SUMS").read_text().splitlines()]
    per = {k: [x for x in decs if ("molformer" in x) == (k == "QM9")] for k in runs}  # the QM9 decoder carries its encoder
    return "; ".join(f"{k}: {len(encs[k])} encoder ({', '.join(encs[k])}), {len(per[k])} decoder ({', '.join(per[k])})"
                     for k in runs)


def _fig_runs():
    """Figure 1's runs (paper_numbers.RUNS, one line each), grouped by the d in each run's name."""
    by_d = {}
    for run in RUNS:
        enc, d = re.fullmatch(r"(.+)_d(\d+)", run).groups()
        by_d.setdefault(int(d), []).append(enc)
    return f"{len(RUNS)} runs: " + "; ".join(f"{len(e)} encoders at d = {d} ({', '.join(e)})" for d, e in sorted(by_d.items()))


def _literal(func, pattern):
    """A constant written inline in a function's code (the source is the setting)."""
    return re.search(pattern, inspect.getsource(func)).group(1)


def _bootstrap():
    """Resamples, the significance level and the percentile interval of the block bootstrap."""
    lo, hi = (float(q) for q in _literal(rr.cluster_bootstrap, r"percentile\(vals, \[([0-9., ]+)\]").split(","))
    return (f"{rr.N_BOOT} resamples; significance p <= {_literal(common.sig, r'<= ([0-9.]+)')}; "
            f"{hi - lo:g}% intervals ({lo:g}th to {hi:g}th percentile)")


def _blocks():
    """BLOCKS_MAIN, and that the alpha* bootstrap records hold a bootstrap at that block count."""
    for enc in ENCS:
        for r in jsonl(ALPHA_STAR / f"11_review_robustness_alpha_star_{enc}.jsonl"):
            if r.get("row") == "result":
                assert str(rr.BLOCKS_MAIN) in r["bootstrap"], (enc, list(r["bootstrap"]))
    return rr.BLOCKS_MAIN
