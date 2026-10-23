"""Golden cases: the synthetic physics chain (spec 4.2 step 2), production paths no smoke mode reaches.

n = 3000 rows at D = 32 (tests/golden/fixtures.py), d = 2, decoder hidden 16,16,16, the full pcp.MAX_EPOCHS = 600.
The fixture has 3000 rows, not the galaxy constant 86,471, so every physics step passes --expected-rows 3000 (the
loader shims check the row count against pl.EXPECTED_N_PHYSICS_ROWS; the label map, sentinels and every other
galaxy default stay in force). chain_galaxy also carries every error path that needs the chain's geometry.
"""
from typing import Tuple

from case_model import D, DUP_THREADS, II, NS, PFS, RR, RR_REPORT, STEM, THIN, Case, S

EMB = ("--parquet-path", "{fx}/embeddings.parquet", "--embedding-column", "synth_galaxies")
GAL = ("--label-table", "{fx}/labels_galaxy.parquet", "--expected-rows", "3000")
MOL_FLAGS = ("--labels", "gap,mu,alpha,cv", "--label-map", "identity", "--expected-rows", "3000",
             "--d-file-sha256", "sha256:{inputs}/synth_d.json")
MOL = ("--label-table", "{fx}/labels_molecule.parquet", *MOL_FLAGS)
GEO = "{case}/geo/09_probe_facing_geometry_d2_seed0.npz"
FIT = ("--mode", "physics", "--d-values", "2", "--fit-seed", "0", "--hidden", "16,16,16", "--hessian-xfit",
       "--n-permutations", "20", "--geometry-out", "{case}/geo", "--threads", "8")
STORED = ("--mode", "physics", "--d-values", "2", "--geometry-root", "{case}/georoot", "--n-permutations", "20",
          "--threads", "8")
NS_ARGS = ("--mode", "physics", "--d", "2", "--geometry-npz", GEO, "--arrays-out", "{case}/ns.npz", "--threads", "8")
THIN_ARGS = (*EMB, "--arrays-npz", "{case}/ns.npz", "--out", "{case}/thin.npz", "--threads", "8")
SEED = ("--tree", "{tree}", "--embeddings", "{fx}/embeddings.parquet", "--column", "synth_galaxies", "--expected-rows",
        "3000")
NO_LABELS = "{case}/no_such_labels.parquet"


def rr(flags: Tuple[str, ...] = ("--expected-rows", "3000"), split: str = "{case}/pfs_fit.jsonl",
       record: str = "{case}/rr.jsonl", threads: Tuple[str, ...] = ("--threads", "8"), geo_sha: str = "sha256:" + GEO,
       table: str = "{fx}/labels_galaxy.parquet", label_sha: str = "sha256:{fx}/labels_galaxy.parquet",
       extra: Tuple[str, ...] = ()) -> Tuple[str, ...]:
    """rr --guard exact against outputs 1 (the fit record) and 4 (the ns arrays), non-smoke."""
    return ("PY", RR, "--encoder", "synth", "--geometry-npz", GEO, "--geometry-sha256", geo_sha, *EMB,
            "--label-table", table, "--label-table-sha256", label_sha, "--published-split", split,
            "--published-cf", "{case}/ns.npz", "--guard", "exact", *threads, "--record-path", record,
            "--n-perm", "20", "--n-boot", "30", "--d", "2", *flags, *extra)


ERR_RR = "{case}/err_rr.jsonl"
NS_ERR_OUT = ("{case}/err_ns.jsonl", "{case}/err_ns.npz")
NS_ERR = ("--mode", "physics", "--d", "2", "--geometry-npz", GEO, "--arrays-out", NS_ERR_OUT[1], "--threads", "8",
          "--record-path", NS_ERR_OUT[0])

CASES = (
    Case("chain_galaxy", "local", (
        S("fit", "PY", PFS, *FIT, *EMB, *GAL, "--record-path", "{case}/pfs_fit.jsonl"),
        S("georoot", "@copy", GEO, "{case}/georoot/09_probe_facing_geometry_d2.npz"),
        S("stored", "PY", PFS, *STORED, *EMB, *GAL, "--record-path", "{case}/pfs_stored.jsonl"),
        S("alpha1", "PY", PFS, *STORED, *EMB, *GAL, "--alpha", "1", "--record-path", "{case}/pfs_alpha1.jsonl"),
        S("ns", "PY", NS, *NS_ARGS, *EMB, *GAL, "--record-path", "{case}/ns.jsonl"),
        S("thin", "PY", THIN, *THIN_ARGS),
        S("rr", *rr()),
        S("rr_report", "PY", RR_REPORT, "--record-path", "{case}/rr.jsonl", "--out-dir", "{case}/rr_report"),
        S("ii_root", "@copy", GEO, "{case}/sweeproot/geometry/synth/09_probe_facing_geometry_d2_seed0.npz"),
        S("ii", "PY", II, "--root", "{case}/sweeproot", "--encoders", "synth", "--d", "2", "--out", "{case}/ii",
          "--threads", "4"),
        # the sealed embeddings loader through its cache-hit path (no --parquet-path)
        S("sealed_seed", "PY", f"{D}/sealed_cache.py", *SEED, env={"EFFDIM_CACHE_DIR": "{case}/sealed_cache"}),
        S("sealed", "PY", PFS, *STORED, *GAL, "--record-path", "{case}/pfs_sealed.jsonl",
          env={"EFFDIM_CACHE_DIR": "{case}/sealed_cache"}),
        # undefined partials from a mostly-NaN label: the "reason" key of ppf.partial_row
        S("mostly_nan", "PY", PFS, *STORED, *EMB, "--label-table", "{fx}/labels_mostly_nan.parquet", "--expected-rows",
          "3000", "--record-path", "{case}/pfs_mostly_nan.jsonl"),
        # error paths that need the chain's geometry
        S("bad_anchor_npz", "PY", f"{D}/npz_edit.py", GEO, "{case}/georoot_bad/09_probe_facing_geometry_d2.npz"),
        S("err_anchor", "PY", PFS, "--mode", "physics", "--d-values", "2", "--geometry-root", "{case}/georoot_bad",
          "--n-permutations", "20", "--threads", "8", *EMB, *GAL, "--record-path", "{case}/err_anchor.jsonl", exit=1),
        S("bad_manifest_seed", "PY", f"{D}/sealed_cache.py", *SEED, "--bad-manifest",
          env={"EFFDIM_CACHE_DIR": "{case}/bad_cache"}),
        S("err_manifest", "PY", PFS, *STORED, *GAL, "--record-path", "{case}/err_manifest.jsonl",
          env={"EFFDIM_CACHE_DIR": "{case}/bad_cache"}, exit=1, absent=("{case}/err_manifest.jsonl",)),
        S("err_shim_rows", "PY", PFS, *STORED, *EMB, "--label-table", "{fx}/labels_galaxy.parquet", "--expected-rows",
          "2999", "--record-path", "{case}/err_shim_rows.jsonl", exit=1, absent=("{case}/err_shim_rows.jsonl",)),
        S("err_rr_guard", *rr(split="{case}/pfs_alpha1.jsonl", record="{case}/err_rr_guard.jsonl"), exit=1,
          absent=("{case}/err_rr_guard.jsonl",)),
        S("err_ns_shim_rows", "PY", NS, *NS_ERR, *EMB, "--label-table", "{fx}/labels_galaxy.parquet", "--expected-rows",
          "2999", exit=1, absent=NS_ERR_OUT),
        S("err_ns_label_rows", "PY", NS, *NS_ERR, *EMB, "--label-table", "{fx}/labels_short.parquet", "--expected-rows",
          "3000", exit=1, absent=NS_ERR_OUT),
        # pfs error precedence: domain flags -> deterministic -> CUDA refusal -> shims -> --alpha -> threads -> stem
        S("prec_pfs_cuda", "PY", PFS, "--mode", "physics", "--deterministic", "--device", "cuda", "--label-table",
          NO_LABELS, *DUP_THREADS, "--record-path", STEM, exit=1, absent=(STEM,)),
        S("prec_pfs_shim", "PY", PFS, "--mode", "physics", "--label-table", NO_LABELS, *DUP_THREADS, "--record-path", STEM,
          exit=1, absent=(STEM,)),
        S("prec_pfs_threads", "PY", PFS, "--mode", "smoke", "--alpha", "1", *DUP_THREADS, "--record-path", STEM, exit=1,
          absent=(STEM,)),
        S("prec_pfs_stem", "PY", PFS, "--mode", "smoke", "--threads", "8", "--record-path", STEM, exit=1, absent=(STEM,)),
        # rr error precedence: stem -> threads -> cf-thread check -> domain flags -> geometry sha -> label sha
        S("prec_rr_stem", *rr(record=STEM, threads=DUP_THREADS), exit=1, absent=(STEM,)),
        S("prec_rr_threads", *rr(record=ERR_RR, threads=DUP_THREADS, extra=("--published-cf-record", "{case}/ns.jsonl")),
          exit=1, absent=(ERR_RR,)),
        S("prec_rr_cf_threads", *rr(record=ERR_RR, threads=("--threads", "4"), geo_sha="0" * 64,
                                    extra=("--published-cf-record", "{case}/ns.jsonl")), exit=1, absent=(ERR_RR,)),
        S("prec_rr_geometry_sha", *rr(record=ERR_RR, geo_sha="0" * 64, label_sha="1" * 64), exit=1, absent=(ERR_RR,)),
        S("prec_rr_label_sha", *rr(record=ERR_RR, label_sha="1" * 64), exit=1, absent=(ERR_RR,)),
        S("prec_rr_label_table_missing", *rr(record=ERR_RR, table=NO_LABELS), exit=1, absent=(ERR_RR,)),
    ), ("{case}/pfs_fit.jsonl", GEO, "{case}/pfs_stored.jsonl", "{case}/pfs_alpha1.jsonl", "{case}/ns.jsonl",
        "{case}/ns.npz", "{case}/thin.npz", "{case}/rr.jsonl", "{case}/rr_report/REPORT.md",
        "{case}/ii/ii_rank_synth_d2.json", "{case}/ii/ii_rank_synth_d2_spectra.npz", "{case}/pfs_sealed.jsonl",
        "{case}/pfs_mostly_nan.jsonl")),
    # GPU code paths on CPU: "cpu:0" != "cpu" turns on forward-mode geometry and float32 scoring; no CUDA call happens
    Case("chain_cpu0", "local", (
        S("fit", "PY", PFS, *FIT, "--device", "cpu:0", "--deterministic", *EMB, *GAL, "--record-path",
          "{case}/pfs_fit.jsonl"),
        S("ns", "PY", NS, *NS_ARGS, *EMB, *GAL, "--record-path", "{case}/ns.jsonl"),
        S("rr", *rr()),
    ), ("{case}/pfs_fit.jsonl", GEO, "{case}/ns.jsonl", "{case}/ns.npz", "{case}/rr.jsonl")),
    # molecule variant: identity label map, expected rows and the d-file sha (the QM9 flags and their domain_env keys)
    Case("chain_molecule", "local", (
        S("fit", "PY", PFS, *FIT, *EMB, *MOL, "--record-path", "{case}/pfs_fit.jsonl"),
        S("ns", "PY", NS, *NS_ARGS, *EMB, *MOL, "--record-path", "{case}/ns.jsonl"),
        S("thin", "PY", THIN, *THIN_ARGS),
        S("rr", *rr(MOL_FLAGS, table="{fx}/labels_molecule.parquet", label_sha="sha256:{fx}/labels_molecule.parquet")),
    ), ("{case}/pfs_fit.jsonl", GEO, "{case}/ns.jsonl", "{case}/ns.npz", "{case}/thin.npz", "{case}/rr.jsonl")),
)
