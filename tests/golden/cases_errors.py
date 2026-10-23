"""Golden cases: error paths that need no geometry (per-command production-stem refusal, tf error precedence) and the
branch-only record keys driven in-process (spec 4.2 step 2: error paths, conditional keys, sealed label loader)."""
from case_model import ADJ, D, DUP_THREADS, FPFS, FX, NS, PPF, STEM, TF, Case, S

ADJ_STEM = "{case}/09_instrument_adjudication_golden.jsonl"
TF_REC = "{case}/tf.jsonl"

CASES = (
    Case("errors_misc", "local", (
        S("stem_ppf", "PY", PPF, "--mode", "smoke", "--threads", "8", "--record-path", STEM, exit=1, absent=(STEM,)),
        S("stem_ns", "PY", NS, "--mode", "smoke", "--threads", "8", "--record-path", STEM, exit=1, absent=(STEM,)),
        S("stem_fx", "PY", FX, "--mode", "smoke", "--threads", "8", "--record-path", ADJ_STEM, exit=1, absent=(ADJ_STEM,)),
        S("stem_fpfs", "PY", FPFS, "--mode", "smoke", "--threads", "8", "--record-path", STEM, exit=1, absent=(STEM,)),
        S("stem_adj", "PY", ADJ, "--mode", "smoke", "--threads", "8", "--record-path", STEM, exit=1, absent=(STEM,)),
        # tf error precedence: stem -> threads assert -> deterministic -> CUDA refusal
        S("prec_tf_stem", "PY", TF, "--mode", "small", "--deterministic", "--device", "cuda", *DUP_THREADS,
          "--record-path", STEM, exit=1, absent=(STEM,)),
        S("prec_tf_threads", "PY", TF, "--mode", "small", "--deterministic", "--device", "cuda", *DUP_THREADS,
          "--record-path", TF_REC, exit=1, absent=(TF_REC,)),
        S("prec_tf_cuda", "PY", TF, "--mode", "small", "--deterministic", "--device", "cuda", "--threads", "8",
          "--record-path", TF_REC, exit=1, absent=(TF_REC,)),
    )),
    Case("conditional_keys", "local", (S("run", "PY", f"{D}/conditional_keys.py", "--tree", "{tree}", "--out",
                                         "{case}/rows"),),
         ("{case}/rows/fx_rows.jsonl", "{case}/rows/ns_rows.jsonl", "{case}/rows/adj_rows.jsonl")),
    Case("sealed_labels", "local", (S("run", "PY", f"{D}/sealed_labels.py", "--tree", "{tree}", "--out",
                                      "{case}/sealed_labels.json"),), ("{case}/sealed_labels.json",)),
)
