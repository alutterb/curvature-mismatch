"""The linear-floor tests' fixture: the reliability tests' smoke fixture (the published code's own smoke run, its data,
anchors, 2,048-style panel and decoder geometry rebuilt) plus a ksplit-style frozen split of it (curvature_split.
freeze_split at the smoke size: 8 blocks, 4 halvings, ring k 256) and the kNN distances of the baseline."""

import numpy as np
from _reliability_fixture import Smoke

from curvyprobes.data.surrogates import knn_indices
from curvyprobes.experiments import curvature_split as cs
from curvyprobes.experiments import linear_floor as lf


class Floor(Smoke):
    def __init__(self, tmp):
        super().__init__(tmp)
        self.frozen = cs.freeze_split(self.X, self.a, self.panel, cs.Config(k_ring=256, n_blocks=8, n_halvings=4))
        knn10 = knn_indices(self.X, 10)
        self.dist10 = np.linalg.norm(self.X - self.X[knn10[:, -1]], axis=1)
        self.cfg = lf.Config(
            sizes=(800,),
            n_seeds=1,
            n_boot=50,
            n_landmarks=200,
            gamma_c=(1.0,),
            lam_k=(-3,),
            n_pairs=300,
            n_blocks=8,
            n_near=5,
            knn_ks=(5, 20),
        )
        rng = np.random.default_rng(0)
        self.anchor_labels = {"photo_z": rng.standard_normal(self.a.size), "mag_r": rng.standard_normal(self.a.size)}
        self.y = np.asarray(self.labels["nonlin_with_nan"], dtype=np.float64)
