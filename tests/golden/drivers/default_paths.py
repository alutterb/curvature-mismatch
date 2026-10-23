"""Golden driver: every __file__-relative default path, resolved (spec 4.2 step 2, resolved default paths).

Run with EFFDIM_CACHE_DIR and EFFDIM_09_OUTPUT_ROOT unset. Prints "name<TAB>path" lines, sorted. A path under the
resolved target of a local record-store link (curvature-experiment/.cache or notebooks/.cache, untracked symlinks in a
working copy) is printed under the link's own path, so a working copy and a clean checkout print the same text.
argparse defaults inside main() are read by letting main() parse a minimal argv and stopping it right after. A dangling
link is refused before any import, because pu_manifold.cache creates CACHE_DIR (parents included) at import time.

Usage: python default_paths.py --tree T
"""
import argparse
import importlib
import importlib.util
import os
import sys
from pathlib import Path


class _Stop(Exception):
    pass


def _parsed_defaults(main, argv):
    seen = {}
    real = argparse.ArgumentParser.parse_args

    def capture(self, args=None, namespace=None):
        seen.update(vars(real(self, args, namespace)))
        raise _Stop

    argparse.ArgumentParser.parse_args = capture
    saved = sys.argv
    sys.argv = ["x"] + argv
    try:
        main()
    except _Stop:
        pass
    finally:
        argparse.ArgumentParser.parse_args = real
        sys.argv = saved
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    a = ap.parse_args()
    assert not os.environ.get("EFFDIM_CACHE_DIR") and not os.environ.get("EFFDIM_09_OUTPUT_ROOT")
    tree = Path(a.tree)
    ce = tree / "curvature-experiment"
    sys.argv = ["x"]
    sys.path.insert(0, str(ce))
    links = [(os.path.realpath(p), str(p)) for p in (ce / ".cache", tree / "notebooks" / ".cache") if p.is_symlink()]
    dangling = [link for real, link in links if not os.path.isdir(real)]
    if dangling:      # pu_manifold.cache would mkdir(parents=True) through the link, into the record store's tree
        raise SystemExit(f"record-store link points nowhere, refusing to import pu_manifold.cache: {dangling}")

    def show(v) -> str:
        s = str(v)
        for real, link in links:
            if s == real or s.startswith(real + os.sep):
                return link + s[len(real):]
        return s

    out = {}
    from pu_manifold import cache
    from pu_manifold import physics_curvature_probe as pcp
    out["pu_manifold.cache.CACHE_DIR"] = cache.CACHE_DIR
    out["pu_manifold.physics_curvature_probe.resolve_output_root()"] = pcp.resolve_output_root()
    for name in ("09_fixture_probe_decodability_run", "09_fixture_probe_facing_run", "09_fixture_probe_facing_split_run",
                 "09_instrument_adjudication_run", "09_physics_probe_facing_run", "09_physics_probe_facing_split_run",
                 "09_physics_normal_scaling_run", "10_tensor_fidelity_run"):
        spec = importlib.util.spec_from_file_location(f"golden_{name}", ce / "runners" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out[f"runners/{name}.DEFAULT_RECORD_PATH"] = mod.DEFAULT_RECORD_PATH
    for name in ("10_tensor_fidelity_report", "11_review_robustness_report"):
        spec = importlib.util.spec_from_file_location(f"golden_{name}", ce / "runners" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out[f"runners/{name}.DEFAULT_OUT"] = mod.DEFAULT_OUT
        out[f"runners/{name} --out-dir default"] = _parsed_defaults(mod.main, ["--record-path", "r.jsonl"])["out_dir"]
    from sweep import aggregate, jobs, manifest, qm9_prepare, run_queue
    out["sweep.manifest.DEFAULT_PATH"] = manifest.DEFAULT_PATH
    out["sweep.manifest.MOLECULES_PATH"] = manifest.MOLECULES_PATH
    out["sweep.aggregate.HERE"] = aggregate.HERE
    for k, v in _parsed_defaults(aggregate.main, []).items():
        if k in ("manifest", "d_file", "id_synthetic", "duplicates"):
            out[f"sweep.aggregate --{k.replace('_', '-')} default"] = v
    out["sweep.qm9_prepare.HERE"] = qm9_prepare.HERE
    out["sweep.qm9_prepare.OUT_DIR"] = qm9_prepare.OUT_DIR
    for k, v in _parsed_defaults(qm9_prepare.main, []).items():
        if k in ("work", "out_dir", "manifest"):
            out[f"sweep.qm9_prepare --{k.replace('_', '-')} default"] = v
    out["sweep.jobs --runners default"] = _parsed_defaults(jobs.main, ["--root", "r"])["runners"]
    out["sweep.jobs --manifest default"] = _parsed_defaults(jobs.main, ["--root", "r"])["manifest"]
    rq = _parsed_defaults(run_queue.main, ["--root", "r", "--gpus", "0", "--threads", "1"])
    out["sweep.run_queue --runners default"] = rq["runners"]
    out["sweep.run_queue --manifest default"] = rq["manifest"]
    for k in sorted(out):
        print(f"{k}\t{show(out[k])}")


if __name__ == "__main__":
    main()
