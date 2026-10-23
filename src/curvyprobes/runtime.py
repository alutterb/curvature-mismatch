"""Thread policies and device guards (spec 5.5). Nothing happens at import; cli.py (and, during P3, the runner files)
call these before any numerical import.

RUNNER  (the 09/10/11 runners; runner:16-56): `--threads N` or `--threads=N` from the raw argv, default 8, a non-int
        silently 8; set OMP_NUM_THREADS, MKL_NUM_THREADS, NUMEXPR_NUM_THREADS (never OPENBLAS_NUM_THREADS); then
        import numpy, then import torch, then torch.set_num_threads(n).
II_RANK (12:39-46): only the `--threads N` form, default 4; set OMP, OPENBLAS and MKL; no torch.
NONE    sets nothing.
"""

import os
from typing import List, Optional, Sequence

RUNNER_DEFAULT_THREADS = 8
II_RANK_DEFAULT_THREADS = 4
_applied: Optional[int] = None


def flag_value_from_argv(flag: str, argv: Sequence[str]) -> Optional[str]:
    """Returns the string value passed for `flag` in `argv`, accepting BOTH argparse-standard
    forms (`--flag value` and `--flag=value`), or `None` if `flag` was not passed in either
    form. Kept dependency-free so it can run here, above the torch import."""
    prefix = flag + "="
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(prefix):
            return tok[len(prefix) :]
    return None


def runner_threads(argv: Sequence[str]) -> int:
    """The RUNNER policy's thread count for this argv (runner:31-37)."""
    threads = RUNNER_DEFAULT_THREADS
    threads_arg = flag_value_from_argv("--threads", argv)
    if threads_arg is not None:
        try:
            threads = int(threads_arg)
        except ValueError:
            pass
    return threads


def apply_runner_policy(argv: Sequence[str]) -> int:
    """RUNNER: thread environment, then numpy, then torch, then torch.set_num_threads (runner:38-56). Returns n."""
    global _applied
    n = runner_threads(argv)
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n)
    import numpy  # noqa: F401  (numpy before torch: the import order decides which OpenMP/BLAS runtime starts first)
    import torch

    torch.set_num_threads(n)
    _applied = n
    return n


def ii_rank_threads(argv: List[str]) -> int:
    """The II_RANK policy's thread count (12:44-45): `sys.argv.index("--threads") + 1` form only, default 4."""
    t = argv.index("--threads") + 1 if "--threads" in argv else None
    return int(argv[t]) if t else II_RANK_DEFAULT_THREADS


def apply_ii_rank_policy(argv: List[str]) -> int:
    """II_RANK: OMP, OPENBLAS and MKL thread variables (12:39-41); no torch. Returns n."""
    global _applied
    n = ii_rank_threads(argv)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(n)
    _applied = n
    return n


def applied_threads() -> Optional[int]:
    """The thread count a policy applied in this process (None if none was applied); commands assert it equals their
    parsed --threads, as `runner._THREADS == args.threads` does today."""
    return _applied


def apply_deterministic() -> None:
    """--deterministic (pfs:243-244, tf:282-283): CUBLAS workspace if unset, then torch deterministic algorithms."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)


def refuse_unavailable_cuda(device: str) -> None:
    """The CUDA refusal (pfs:245-246, tf:284-285)."""
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available on this machine")
