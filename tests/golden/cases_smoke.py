"""Golden cases: smoke mode of every command and mode the gate covers (docs/superpowers/harness/run_smoke.sh), the
10/11 smoke runs, and adj's per-command production stems (spec 4.2 step 2)."""
from case_model import ADJ, FPF, FPFS, FX, NS, PFS, PPF, RR, TF, TF_REPORT, THIN, Case, S


def smoke(name: str, runner: str, record: str, *extra: str) -> Case:
    return Case(name, "local", (S("run", "PY", runner, "--mode", "smoke", *extra, "--threads", "8",
                                  "--record-path", "{case}/" + record),), ("{case}/" + record,))


def tf_small(name: str, noise: str) -> object:
    return S(name, "PY", TF, "--mode", "small", "--n", "1000", "--noise", noise, "--seed", "0", "--max-epochs", "5",
             "--threads", "8", "--record-path", "{case}/tf_small.jsonl")


CASES = (
    smoke("smoke_adj", ADJ, "adj.jsonl"),
    smoke("smoke_fx", FX, "fix_dec.jsonl"),
    smoke("smoke_fx_skip_decoder", FX, "fix_dec_skip.jsonl", "--skip-decoder"),
    smoke("smoke_fpf", FPF, "fix_facing.jsonl"),
    smoke("smoke_fpfs", FPFS, "fix_split.jsonl"),
    Case("smoke_ppf", "local", (S("run", "PY", PPF, "--mode", "smoke", "--threads", "8", "--record-path",
                                  "{case}/phys_facing.jsonl"),),
         ("{case}/phys_facing.jsonl", "{case}/outroot/probe-facing/09_probe_facing_geometry_d4.npz")),
    smoke("smoke_pfs", PFS, "phys_split.jsonl"),
    smoke("smoke_pfs_xfit", PFS, "phys_split_xfit.jsonl", "--hessian-xfit"),
    smoke("smoke_pfs_alpha1", PFS, "phys_split_alpha1.jsonl", "--alpha", "1"),
    Case("smoke_ns", "local", (S("run", "PY", NS, "--mode", "smoke", "--threads", "8", "--record-path", "{case}/ns.jsonl",
                                 "--arrays-out", "{case}/ns_arrays.npz"),), ("{case}/ns.jsonl", "{case}/ns_arrays.npz")),
    Case("thin_help", "local", (S("help", "PY", THIN, "--help", stdout=True),), ("{case}/stdout/help.txt",)),
    Case("smoke_tf", "local", (tf_small("noise0", "0"), tf_small("noise0125", "0.125"),
                               S("report", "PY", TF_REPORT, "--record-path", "{case}/tf_small.jsonl", "--out-dir",
                                 "{case}/tf_report")),
         ("{case}/tf_small.jsonl", "{case}/tf_report/REPORT.md", "{case}/tf_report/fig_tensor_fidelity.png")),
    Case("smoke_rr", "local", (S("run", "PY", RR, "--smoke", "--threads", "8", "--record-path", "{case}/rr_smoke.jsonl",
                                 "--n-perm", "20", "--n-boot", "30"),), ("{case}/rr_smoke.jsonl",)),
    # adj writes to a 09_instrument_adjudication* record without refusal: its PRODUCTION_STEMS is ("09_physics_curvature",)
    # while fx also lists 09_instrument_adjudication (pins the per-command stems of a merged refuse_production_record)
    smoke("adj_stem_not_refused", ADJ, "09_instrument_adjudication_golden.jsonl"),
)
