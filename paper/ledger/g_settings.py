"""Settings the paper states: sample sizes, encoders, the decoder, the probe, neighbourhoods and the statistics.

Each value is read from the config constant that sets it (src/curvyprobes/config/, the experiment modules) or from the
environment row of a committed record that was run with it.

"""
import inspect
import re

from _lib import ALPHA_STAR, CE, ENCS, LABELS, RECORDS, alpha_star_table_gen, common, env, num, of_kind, paper_numbers

from curvyprobes.config import prereg_stats as ps
from curvyprobes.config.schema import MULTISCALE_KS
from curvyprobes.experiments import review_robustness as rr
from curvyprobes.experiments.real_r1_inputs import QM9_LABELS


QM9_RUN = CE / "qm9-local-probes" / "records" / "local_probes_molformer_xl_d16.jsonl"


def values():
    import pandas
    envs = {enc: env(RECORDS / f"09_physics_normal_scaling_{enc}_d16.jsonl") for enc in ENCS}
    split = env(RECORDS / "09_physics_probe_facing_split.jsonl")
    further = [env(RECORDS / f"09_physics_probe_facing_split_{enc}.jsonl") for enc in ENCS[1:]]
    (d,) = {dv for e in further for dv in e["d_values"]}
    selected = [r for enc in ENCS for r in of_kind(ALPHA_STAR / f"12_alpha_select_{enc}.jsonl", "result")]
    alphas = sorted({round(r["alpha_star"], 4) for r in selected})
    folds = {len(r["fold_alphas"]) for r in selected}
    lo, hi = (float(x) for x in re.search(r"percentile\(vals, \[([0-9., ]+)\]",
                                           inspect.getsource(rr.cluster_bootstrap)).group(1).split(","))
    sig_level = re.search(r"<= ([0-9.]+)", inspect.getsource(common.sig)).group(1)
    for enc in ENCS:
        for r in of_kind(ALPHA_STAR / f"11_review_robustness_alpha_star_{enc}.jsonl", "result"):
            assert str(rr.BLOCKS_MAIN) in r["bootstrap"], (enc, r["label"])
    bar = re.search(r"k >= (\d+)", inspect.getsource(alpha_star_table_gen.claim_bar)).group(1)
    molecules = pandas.read_parquet(CE.parent / "data" / "qm9" / "qm9_molecules.parquet")
    qm9 = env(QM9_RUN)
    sums = (CE.parent / "decoders" / "SHA256SUMS").read_text().splitlines()
    # the decoder's name carries its seed: decoder_molformer_xl_d16_seed<k>.pt
    seed = re.search(r"seed(\d+)", next(line for line in sums if "molformer_xl" in line).split()[1]).group(1)
    decs = [line.split()[1] for line in sums if line.strip()]
    runs = {"galaxies": CE / "local-probes" / "records" / "local_probes_vit_base_d16.jsonl", "QM9": QM9_RUN}
    scope = []
    for k, path in runs.items():
        encs = sorted({r["encoder"] for r in common.rows(path) if r.get("encoder")})
        per = [dec for dec in decs if ("molformer" in dec) == (k == "QM9")]  # the QM9 decoder carries its encoder
        scope.append(f"{k}: {len(encs)} encoder ({', '.join(encs)}), {len(per)} decoder ({', '.join(per)})")
    return [
        ("set.n_galaxies", str(sorted({e["n"] for e in envs.values()} | {split["n"]}))),
        ("set.encoders", f"{len(ENCS)}: {', '.join(ENCS)}"),
        ("set.encoders.further", f"{len(ENCS) - 1} besides vit_base: {', '.join(ENCS[1:])}"),
        ("set.labels", f"{len(LABELS)}: {', '.join(LABELS)}"),
        ("set.widths", ", ".join(f"{enc} {envs[enc]['in_dim']}" for enc in ENCS)),
        ("set.decoder", f"{len(ps.AE_HIDDEN)} hidden layers {ps.AE_HIDDEN}, activation {ps.AE_ACTIVATION}, "
                        f"fit on {1 - ps.HOLDOUT_FRACTION:.0%} of rows, anchors from {ps.ANCHOR_POOL}"),
        ("set.probe", f"alpha = {ps.ALPHA_RIDGE:g}, {ps.N_OOF_FOLDS} out-of-fold folds"),
        ("set.anchors", f"{ps.N_ANCHORS} anchors, k = {ps.K_NEIGHBOURS}; "
                        f"records: {split['n_anchors']} anchors, k = {split['k']}"),
        ("set.scales", f"{len(MULTISCALE_KS)} scales: {MULTISCALE_KS}"),
        ("set.d", f"d = {d}; split record d_values {split['d_values']}; "
                  f"normal-scaling runs {', '.join(paper_numbers.RUNS)}"),
        ("set.directions", f"d(d+1)/2 = {d * (d + 1) // 2} at d = {d}"),
        ("set.alpha_star.values", ", ".join(num(a) for a in alphas)),
        ("set.alpha_star.folds", f"nested {min(folds)}-fold, one-standard-error rule (probes/alpha_star.py one_se_alpha)"),
        ("set.seed", f"decoder fit seed {sorted({e['fit_seed'] for e in further})}"),
        ("set.bootstrap", f"{rr.N_BOOT} resamples; significance p <= {sig_level}; "
                          f"{hi - lo:g}% intervals ({lo:g}th to {hi:g}th percentile)"),
        ("set.blocks", f"{rr.BLOCKS_MAIN} blocks"),
        ("set.claim_bar", f"{bar} of {len(ENCS)} encoders (alpha_star_table_gen.claim_bar)"),
        ("set.qm9", f"{len(molecules)} molecules"),
        ("set.qm9_labels", f"{len(QM9_LABELS)}: {', '.join(QM9_LABELS)}"),
        ("set.qm9_run", ", ".join(f"{k} = {qm9[k]}" for k in ("d", "n_anchors", "k") if k in qm9)
         + f", decoder seed {seed}"),
        ("set.scope", "; ".join(scope)),
    ]
