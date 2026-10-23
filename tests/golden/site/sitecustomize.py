"""Golden-harness-only startup hook (spec 4.2 step 1). It is on PYTHONPATH only inside golden cases.

GOLDEN_THREADS_OUT=<file>: at exit, append one JSON line with the thread environment, torch.get_num_threads() (when
torch is loaded) and threadpoolctl's view of the loaded BLAS/OpenMP pools, so thread state is part of the golden
without touching the command's code.
GOLDEN_TRACE_DIR=<dir> and GOLDEN_TRACE_MATCH=<substr>[:<substr>...]: record the executed line numbers of every file
whose path contains one of the substrings (sys.monitoring LINE events), one JSON file per process; used only by
tests/golden/check_lines.py, never while goldens are generated or compared.
GOLDEN_TREE=<tree> and GOLDEN_FOREIGN_OUT=<file>: at exit, list in <file> every loaded module of the project
(src/curvyprobes/, curvature-experiment/) that does not come from <tree>; the harness fails the step if it exists.
Every golden process: one single-threaded `torch.exp` right after `import torch` initialises MKL's VML dispatch before
any multithreaded VML call (amendment A8).
"""
import atexit
import json
import os
import sys

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG", "OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES")
_POOL_KEYS = ("user_api", "internal_api", "prefix", "version", "num_threads", "threading_layer", "architecture")


def _dump_threads(path):
    row = {"env": {k: os.environ.get(k) for k in _THREAD_VARS}, "torch_threads": None, "threadpools": []}
    if "torch" in sys.modules:
        row["torch_threads"] = sys.modules["torch"].get_num_threads()
    try:
        import threadpoolctl
        pools = [{k: p.get(k) for k in _POOL_KEYS} for p in threadpoolctl.threadpool_info()]
        row["threadpools"] = sorted(pools, key=lambda p: json.dumps(p, sort_keys=True))
    except Exception as e:  # never let the hook change the command's exit
        row["threadpools"] = f"unavailable: {type(e).__name__}"
    with open(path, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


if os.environ.get("GOLDEN_THREADS_OUT"):
    atexit.register(_dump_threads, os.environ["GOLDEN_THREADS_OUT"])

_OWN = ("/src/curvyprobes/", "/curvature-experiment/")


def _foreign_modules(tree, out):
    # P3 carry-forward: a case must load the project's code only from the tree under test (the editable install of the
    # venv points at one checkout; the differential job runs two). Written only when something foreign was loaded.
    root = os.path.realpath(tree) + os.sep
    bad = sorted({os.path.realpath(f) for f in (getattr(m, "__file__", None) for m in list(sys.modules.values()))
                  if f and any(s in os.path.realpath(f) for s in _OWN) and not os.path.realpath(f).startswith(root)})
    if bad:
        with open(out, "w") as fh:
            fh.write("\n".join(bad) + "\n")


if os.environ.get("GOLDEN_TREE") and os.environ.get("GOLDEN_FOREIGN_OUT"):
    atexit.register(_foreign_modules, os.environ["GOLDEN_TREE"], os.environ["GOLDEN_FOREIGN_OUT"])

if os.environ.get("GOLDEN_TRACE_DIR") and os.environ.get("GOLDEN_TRACE_MATCH"):
    _match = tuple(s for s in os.environ["GOLDEN_TRACE_MATCH"].split(":") if s)
    _lines = {}
    _mon = sys.monitoring
    _TOOL = _mon.PROFILER_ID

    def _on_line(code, line):
        f = code.co_filename
        if any(m in f for m in _match):
            _lines.setdefault(f, set()).add(line)
        return _mon.DISABLE

    def _dump_lines():
        out = os.path.join(os.environ["GOLDEN_TRACE_DIR"], f"lines-{os.getpid()}.json")
        with open(out, "w") as fh:
            json.dump({f: sorted(v) for f, v in _lines.items()}, fh)

    _mon.use_tool_id(_TOOL, "golden-trace")
    _mon.register_callback(_TOOL, _mon.events.LINE, _on_line)
    _mon.set_events(_TOOL, _mon.events.LINE)
    atexit.register(_dump_lines)


# MKL VML dispatch warm-up (determinism finding of P2 Task 14). torch's CPU wheel links MKL statically; its first VML
# call (exp, log, tanh, ...) initialises MKL's code-path dispatch without a lock. When that first call is a large
# tensor op, torch runs it in an OpenMP parallel_for (grain 2048) and the worker threads race the initialisation:
# in about 2-7% of processes one thread computes its chunk on MKL's generic (MKL_CBWR=COMPATIBLE) path, which differs
# in the last bit for a few elements. One single-threaded VML call right after `import torch` initialises the dispatch
# before any parallel call, so every chunk takes the normal path. It reads no data and changes no thread setting.
class _TorchVmlWarmup:
    # Stays on sys.meta_path until torch has executed: a find_spec("torch") probe before the import (transformers
    # and datasets make one) must not remove it. _busy stops the recursion through importlib.util.find_spec below.
    _busy = False

    def find_spec(self, name, path=None, target=None):
        if name != "torch" or self._busy:
            return None
        import importlib.util
        self._busy = True
        try:
            spec = importlib.util.find_spec("torch")
        finally:
            self._busy = False
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module
        finder = self

        def _exec_then_warm(module):
            exec_module(module)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
            module.exp(module.ones(16, dtype=module.float64))

        spec.loader.exec_module = _exec_then_warm
        return spec


sys.meta_path.insert(0, _TorchVmlWarmup())
