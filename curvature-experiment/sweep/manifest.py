"""Encoder manifests for the sweep: the 31-encoder galaxy manifest (encoders.yaml) and the QM9 molecule manifest; moved to curvyprobes.sweep.manifest (P3 step 11).

This module is that module: importing it puts the package module in its place in sys.modules.
"""
import sys

from curvyprobes.sweep import manifest as _module  # noqa: E402

sys.modules[__name__] = _module
