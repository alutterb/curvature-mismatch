"""Synthetic inputs for the golden cases (spec 4.2 step 2). Deterministic (seed 20261006), tree-independent.

  embeddings.parquet          n = 3000 rows, D = 32 (column synth_galaxies, list<float32>): physics mode hard-codes
                              N_ANCHORS = 512 and K_NEIGHBOURS = 2048, so n >= 2560; D >= 32 makes sklearn pick
                              brute-force neighbours, as production does at D = 768.
  labels_galaxy.parquet       the four galaxy label columns under their catalog names; photo_z has NaN rows and
                              mass_med_photoz has -99 sentinel rows.
  labels_molecule.parquet     gap, mu, alpha, cv (the --label-map identity path).
  labels_short.parquet        labels_galaxy without its last row (2999 rows: the label shim's row-count error).
  labels_mostly_nan.parquet   as labels_galaxy, with mag_r_desi 99.5 % NaN (undefined partials, the "reason" key).
  qm9root/hf/molecules/synth384.parquet   n = 2000, D = 384 (column synth384_molecules), rows 10-19 equal rows 0-9;
                              read by sweep.intrinsic_dim and sweep.embedding_duplicates.

Usage: python fixtures.py <out_dir>   (prints sha256 and name of every file written)
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N, D, SEED = 3000, 32, 20261006


def _list_column(X: np.ndarray) -> pa.ListArray:
    n, d = X.shape
    return pa.ListArray.from_arrays(pa.array(np.arange(0, n * d + 1, d, dtype=np.int32)), pa.array(X.astype(np.float32).ravel()))


def write_fixtures(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    z = rng.standard_normal((N, 3))
    X = np.tanh(z @ rng.standard_normal((3, D))) + 0.05 * rng.standard_normal((N, D))
    pq.write_table(pa.table({"synth_galaxies": _list_column(X)}), out / "embeddings.parquet")
    mag = 17.0 + z[:, 0] + 0.3 * z[:, 1] ** 2
    photo_z = 0.1 + 0.05 * np.sin(z[:, 1]) + 0.01 * rng.standard_normal(N)
    photo_z[rng.random(N) < 0.08] = np.nan
    smooth = 1.0 / (1.0 + np.exp(-z[:, 2]))
    mass = 10.0 + 0.5 * z[:, 0] * z[:, 2]
    mass[rng.random(N) < 0.08] = -99.0
    galaxy = {"mag_r_desi": mag, "photo_z": photo_z, "smooth-or-featured_smooth_fraction": smooth, "mass_med_photoz": mass}
    pq.write_table(pa.table(galaxy), out / "labels_galaxy.parquet")
    pq.write_table(pa.table({k: v[:-1] for k, v in galaxy.items()}), out / "labels_short.parquet")
    pq.write_table(pa.table({"gap": z[:, 0] + 0.3 * z[:, 1] ** 2, "mu": np.sin(z[:, 1]), "alpha": z[:, 2] * z[:, 0],
                             "cv": z[:, 0] - z[:, 2] ** 2}), out / "labels_molecule.parquet")
    nan_mag = mag.copy()
    nan_mag[rng.random(N) < 0.995] = np.nan
    pq.write_table(pa.table({**galaxy, "mag_r_desi": nan_mag}), out / "labels_mostly_nan.parquet")
    zm = rng.standard_normal((2000, 8))
    M = np.tanh(zm @ rng.standard_normal((8, 384))) + 0.01 * rng.standard_normal((2000, 384))
    M[10:20] = M[0:10]
    mol = out / "qm9root" / "hf" / "molecules" / "synth384.parquet"
    mol.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"synth384_molecules": _list_column(M)}), mol)


def main(out: Path) -> None:
    write_fixtures(out)
    for f in sorted(p for p in out.rglob("*.parquet")):
        print(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
