"""Phase 9 row-alignment proof runner: the D9-06/07 alignment machinery
(`physics_labels.alignment_r2_curve`/`alignment_verdict`) as a CLI, built in 09-03 and RUN for
real on the execution host in 09-07.

`--mode smoke` is the pre-freeze exercise: the whole proof on synthetic arrays with a known
injected row offset, no HuggingFace read, no `--freeze-commit` required. Exercises both the PASS
branch (aligned case, argmax at shift 0) and the branch D9-08's SEARCH mode reads (offset case,
single clearing alignment at the injected offset).

`--mode manifest` reads both real datasets at full scale and writes dataset metadata ONLY:
row counts, widths, dtypes, per-column finite counts and sentinel counts. Computes no
correlation, no R2, no curvature. Takes every value from the command line, never from the
frozen constants in `physics_labels.py`/`physics_curvature_probe.py`, because it runs BEFORE the
09-05 freeze and produces the evidence 09-04's blocking checkpoint reads to decide them.

`--mode proof` runs D9-06/D9-07 for real: the out-of-fold R2 curve at shift 0 and at every entry
of `physics_labels.ALIGNMENT_SHIFT_SET`, plus `ALIGNMENT_N_PERMUTATIONS` seeded permutations,
then `alignment_verdict` at `ALIGNMENT_MARGIN_R2`. Requires `--freeze-commit` and both frozen
modules' `assert_preregistered()` to pass.

`--mode search` is D9-08's branch: reads the proof record's verdict, and when shift 0 FAILED
reports every alignment that clears the margin, classifying exactly one as a CANDIDATE OFFSET,
two or more as AMBIGUOUS (halt), zero as NO ALIGNMENT FOUND (halt). Never adopts an offset by
itself; adoption is 09-07's blocking developer decision plus a fresh freeze.

Usage:
    python curvature-experiment/runners/09_row_alignment_proof_run.py --mode smoke --record-path curvature-experiment/.cache/09_scratch_alignment.jsonl
    python curvature-experiment/runners/09_row_alignment_proof_run.py --mode manifest --candidate-columns mag_r_desi mag_r photo_z
    python curvature-experiment/runners/09_row_alignment_proof_run.py --mode proof --freeze-commit <sha>
    python curvature-experiment/runners/09_row_alignment_proof_run.py --mode search --freeze-commit <sha>
"""
import runpy
from pathlib import Path

if __name__ == "__main__":       # P3 step 15: the runner lives in legacy/runners/ on a frozen copy of pu_manifold
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "legacy" / "runners" / "09_row_alignment_proof_run.py"),
                   run_name="__main__")
