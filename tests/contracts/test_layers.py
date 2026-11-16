"""Layer contract of src/curvyprobes (spec 5.6): a lower layer never imports a higher one, plus the named rules.

L7 cli; L6 sweep, qm9; L5 experiments; L4 reports; L3 probes, models.fit, models.smooth_predictor, fixtures;
L2 geometry, models.autoencoder, data; L1 stats, storage; L0 runtime, config, third_party. geometry never imports
models; reports never imports experiments or torch; sweep never imports experiments, models or torch; qm9 imports only
sweep.manifest from sweep;
torch only in the [torch] modules (plus runtime and cli, which apply the RUNNER thread policy, and the experiments,
whose moved bodies call torch); package imports are absolute; nothing imports the old trees (pu_manifold, sweep,
third_party at top level, runners) or paper. Every import statement counts, at module level or inside a function.
"""
import ast
from pathlib import Path
from typing import Dict, List, Optional

PKG = Path(__file__).resolve().parents[2] / "src" / "curvyprobes"
LAYER = {"cli": 7, "__main__": 7, "sweep": 6, "qm9": 6, "experiments": 5, "reports": 4, "probes": 3, "models.fit": 3,
         "models.smooth_predictor": 3, "fixtures": 3, "geometry": 2, "models.autoencoder": 2, "data": 2, "stats": 1,
         "storage": 1, "runtime": 0, "config": 0, "third_party": 0, "": 0}
TORCH = ("models.autoencoder", "models.fit", "models.smooth_predictor", "geometry.decoder", "geometry.fidelity",
         "fixtures", "qm9.embed", "experiments", "runtime", "cli")
FORBIDDEN_TOP = ("pu_manifold", "sweep", "third_party", "paper", "runners")


def _under(mod: str, prefix: str) -> bool:
    return prefix == "" or mod == prefix or mod.startswith(prefix + ".")


def layer(mod: str) -> int:
    return LAYER[max((k for k in LAYER if _under(mod, k)), key=len)]


def modules(root: Path) -> Dict[str, Path]:
    out = {}
    for f in sorted(root.rglob("*.py")):
        rel = f.relative_to(root).with_suffix("").parts
        out[".".join(rel[:-1] if rel[-1] == "__init__" else rel)] = f
    return out


def _target(name: str) -> Optional[str]:
    """The module path inside the package ("" for the package itself), or None for another package."""
    if name == "curvyprobes":
        return ""
    return name[len("curvyprobes."):] if name.startswith("curvyprobes.") else None


def violations(root: Path) -> List[str]:
    known = modules(root)
    bad: List[str] = []
    for mod, f in known.items():
        for node in ast.walk(ast.parse(f.read_text())):
            names: List[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    bad.append(f"{mod}: relative import (package imports are absolute)")
                    continue
                base = node.module or ""
                names = [base] + [f"{base}.{a.name}" for a in node.names if f"{base}.{a.name}"[len("curvyprobes."):] in known]
            for name in names:
                top = name.split(".")[0]
                if top in FORBIDDEN_TOP:
                    bad.append(f"{mod}: imports {name} (an old tree or paper)")
                if top == "torch" and not any(_under(mod, t) for t in TORCH):
                    bad.append(f"{mod}: imports torch")
                tgt = _target(name)
                if tgt is None or tgt == mod:
                    continue
                if layer(tgt) > layer(mod):
                    bad.append(f"{mod} (L{layer(mod)}) imports {tgt} (L{layer(tgt)})")
                if _under(mod, "geometry") and _under(tgt, "models"):
                    bad.append(f"{mod}: geometry imports {tgt}")
                if _under(mod, "reports") and _under(tgt, "experiments"):
                    bad.append(f"{mod}: reports imports {tgt}")
                if _under(mod, "sweep") and (_under(tgt, "experiments") or _under(tgt, "models")):
                    bad.append(f"{mod}: sweep imports {tgt}")
                if _under(mod, "qm9") and _under(tgt, "sweep") and tgt not in ("sweep", "sweep.manifest"):
                    bad.append(f"{mod}: qm9 imports {tgt} (only sweep.manifest)")
    return bad


def test_the_package_keeps_its_layers():
    assert PKG.is_dir()
    assert violations(PKG) == []


def test_each_rule_is_detected(tmp_path):
    root = tmp_path / "curvyprobes"
    files = {"__init__.py": "", "stats.py": "from curvyprobes.experiments import x\n",
             "geometry/__init__.py": "", "geometry/algebra.py": "from curvyprobes.models import fit\n",
             "models/__init__.py": "", "models/fit.py": "import torch\n",
             "reports/__init__.py": "", "reports/x.py": "import torch\nfrom curvyprobes import experiments\n",
             "experiments/__init__.py": "", "experiments/x.py": "import torch\nfrom . import y\n",
             "qm9/__init__.py": "", "qm9/a.py": "from curvyprobes.sweep.jobs import Layout\nfrom curvyprobes.sweep import manifest\n",
             "sweep/__init__.py": "", "sweep/jobs.py": "", "sweep/manifest.py": "import sweep.extract\n",
             "data/__init__.py": "", "data/labels.py": "def f():\n    from pu_manifold import cache\n"}
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    assert sorted(violations(root)) == sorted([
        "stats (L1) imports experiments (L5)", "stats (L1) imports experiments.x (L5)",
        "geometry.algebra: geometry imports models", "geometry.algebra: geometry imports models.fit",
        "geometry.algebra (L2) imports models.fit (L3)",
        "reports.x: imports torch", "reports.x (L4) imports experiments (L5)", "reports.x: reports imports experiments",
        "experiments.x: relative import (package imports are absolute)",
        "qm9.a: qm9 imports sweep.jobs (only sweep.manifest)",
        "sweep.manifest: imports sweep.extract (an old tree or paper)",
        "data.labels: imports pu_manifold (an old tree or paper)"])
