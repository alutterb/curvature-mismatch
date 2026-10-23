"""Golden cases, CI tier (spec 4.2 step 5): float64 numpy-only single-threaded stages on fixed arrays, and the report
writers (TF report, RR report, sweep aggregate, QM9 report) on fixed records. CI compares these against the stored
goldens; every other case is compared in CI only differentially (old vs new on one runner)."""
from case_model import D, RR_REPORT, TF_REPORT, Case, S


def stage(name: str, out: str) -> Case:
    return Case(f"ci_{name}", "ci", (S("run", "PY", f"{D}/ci_stages.py", name, "--tree", "{tree}", "--out", "{case}/out",
                                       "--threads", "1"),), tuple(f"{{case}}/out/{o}" for o in out.split(",")))


CASES = (
    stage("ii_spectrum", "ii_spectra.npz,run_encoder.json"),
    stage("scaling_at_anchor", "scaling_at_anchor.json"),
    stage("local_quadratics", "local_quadratics.npz"),
    Case("ci_report_tf", "ci", (S("run", "PY", TF_REPORT, "--record-path", "{ci_inputs}/tf/tf_small.jsonl", "--out-dir",
                                  "{case}/tf_report"),), ("{case}/tf_report/REPORT.md",)),
    Case("ci_report_rr", "ci", (S("run", "PY", RR_REPORT, "--record-path", "{ci_inputs}/rr/rr.jsonl", "--out-dir",
                                  "{case}/rr_report"),), ("{case}/rr_report/REPORT.md",)),
    Case("ci_aggregate_galaxy", "ci", (S("run", "PY", "-m", "sweep.aggregate", "--manifest", "{inputs}/synth.yaml",
                                         "--records", "{ci_inputs}/scaling/records", "--arrays",
                                         "{ci_inputs}/scaling/arrays", "--out", "{case}/scaling"),),
         ("{case}/scaling/SCALING_REPORT.md", "{case}/scaling/tab_scaling_main.tex")),
    Case("ci_aggregate_qm9", "ci", (S("run", "PY", "-m", "sweep.aggregate", "--manifest", "{inputs}/synth_mol.yaml",
                                      "--records", "{ci_inputs}/qm9/records", "--arrays", "{ci_inputs}/qm9/arrays",
                                      "--out", "{case}/qm9", "--d-file", "{inputs}/synth_d.json", "--timing-dir",
                                      "{inputs}/timing", "--id-synthetic", "{ci_inputs}/qm9/id_synthetic.json",
                                      "--duplicates", "{ci_inputs}/qm9/dups.json"),), ("{case}/qm9/QM9_REPORT.md",)),
)

# canonical outputs of local cases, copied once into tests/golden/data/ci_inputs by `harness.py ci-inputs`
CI_INPUTS = (
    ("smoke_tf/tf_small.jsonl", "tf/tf_small.jsonl"),
    ("chain_galaxy/rr.jsonl", "rr/rr.jsonl"),
    ("chain_galaxy/pfs_fit.jsonl", "scaling/records/scaling__synth__main_xfit.jsonl"),
    ("chain_galaxy/ns.jsonl", "scaling/records/scaling__synth__cf.jsonl"),
    ("chain_galaxy/rr.jsonl", "scaling/records/scaling__synth__robust.jsonl"),
    ("chain_galaxy/ns.npz", "scaling/arrays/scaling__synth__cf.npz"),
    ("chain_galaxy/thin.npz", "scaling/arrays/scaling__synth__thin.npz"),
    ("chain_molecule/pfs_fit.jsonl", "qm9/records/scaling__synth__main_xfit.jsonl"),
    ("chain_molecule/ns.jsonl", "qm9/records/scaling__synth__cf.jsonl"),
    ("chain_molecule/rr.jsonl", "qm9/records/scaling__synth__robust.jsonl"),
    ("chain_molecule/ns.npz", "qm9/arrays/scaling__synth__cf.npz"),
    ("chain_molecule/thin.npz", "qm9/arrays/scaling__synth__thin.npz"),
    ("intrinsic_synthetic/id_synthetic.json", "qm9/id_synthetic.json"),
    ("duplicates/dups.json", "qm9/dups.json"),
)
