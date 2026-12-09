"""Thread policies (spec 5.5). Nothing happens at import; cli.py (and, during P3, the runner files) call these before
any numerical import.

RUNNER  (the 09/10/11 runners; runner:16-56): `--threads N` or `--threads=N` from the raw argv, default 8, a non-int
        silently 8; set OMP_NUM_THREADS, MKL_NUM_THREADS, NUMEXPR_NUM_THREADS (never OPENBLAS_NUM_THREADS); then
        import numpy, then import torch, then torch.set_num_threads(n).
II_RANK (12:39-46): only the `--threads N` form, default 4; set OMP, OPENBLAS and MKL; no torch.
NONE    sets nothing.
"""

import os
from typing import List, Optional, Sequence


_applied: Optional[int] = None


def flag_value_from_argv(flag: str, argv: Sequence[str]) -> Optional[str]:
    """The value of `flag` in either argparse-standard form (`flag N` or `flag=N`), else None; kept dependency-free
    so it can run above the torch import."""
    for i, token in enumerate(argv):
        if token == flag and i + 1 < len(argv):
            return argv[i + 1]
        if token.startswith(flag + "="):
            return token[len(flag) + 1:]
    return None


def apply_runner_policy(argv: Sequence[str]) -> int:
    global _applied
    n = 8
    value = flag_value_from_argv("--threads", argv)
    if value is not None:
        try:
            n = int(value)
        except ValueError:
            pass  # a non-int is silently 8
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):  # never OPENBLAS_NUM_THREADS
        os.environ[var] = str(n)
    # numpy before torch: the import order decides which OpenMP/BLAS runtime starts first
    import numpy  # noqa: F401
    import torch

    torch.set_num_threads(n)
    _applied = n
    return n


def apply_ii_rank_policy(argv: List[str]) -> int:
    global _applied
    n = int(argv[argv.index("--threads") + 1]) if "--threads" in argv else 4
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(n)
    _applied = n
    return n


def applied_threads() -> Optional[int]:
    """The thread count a policy applied in this process (None if none ran)."""
    return _applied
