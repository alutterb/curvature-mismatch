"""The synthetic sheet of the curvature-split tests: Test 1's positive-control sheet x(z) = (z, z^T A z / 2), z in
[-1, 1]^2, one normal direction, so every column of B_a is a multiple of II_a and a field orthogonal to II_a at every
anchor is outside the global span (the spec's "synthetic sheet only" checks). Anchors at random with overlapping
400-point panels; a label y = c.x + kappa g + noise with g = z^T K z / 2, K orthogonal to A."""
import numpy as np

from curvyprobes.experiments import curvature_split as ks
from curvyprobes.experiments.curvature_capacity import Inputs, sha256_bytes
from curvyprobes.geometry.local_fit import ii_frames
from curvyprobes.probes.panels import knn_panel

CFG = ks.Config(n_halvings=4, n_haar=40, n_perm=40, n_radius_bins=4, n_boot=200, n_boot_cal=50, n_blocks=16,
                k_ring=800)
N, B, K_PANEL, KAPPA, SIGMA = 20000, 96, 400, 0.05, 0.002


class Sheet:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((1, 2, 2))
        A = 0.5 * (A + np.swapaxes(A, 1, 2))
        Z = rng.uniform(-1.0, 1.0, (N, 2))
        X = np.concatenate([Z, 0.5 * np.einsum("ni,jik,nk->nj", Z, A, Z)], axis=1)
        a = np.sort(rng.choice(np.flatnonzero(np.abs(Z).max(axis=1) < 0.8), B, replace=False))
        self.J = np.concatenate([np.broadcast_to(np.eye(2), (B, 2, 2)), np.einsum("jik,nk->nji", A, Z[a])], axis=1)
        self.H = np.concatenate([np.zeros((B, 2, 2, 2)), np.broadcast_to(A, (B, 1, 2, 2))], axis=1)
        pan = knn_panel(X, a, K_PANEL)
        self.panel = {"indices": pan["indices"], "distances": pan["distances"], "anchor_idx": a,
                      "x_sha256": np.array(sha256_bytes(X)), "k_panel": np.array(K_PANEL)}
        self.X, self.Z, self.a, self.A = X, Z, a, A[0]
        self.frozen = ks.freeze_split(X, a, self.panel, CFG)
        self.Q = ii_frames(self.J, self.H, X[a], radial=False)["Q"]
        K0 = np.array([[1.0, 0.0], [0.0, -1.0]])
        Af = self.A / np.linalg.norm(self.A)
        self.K = K0 - np.sum(K0 * Af) * Af  # orthogonal to A: its Hessian is off II_a at every anchor
        r = np.random.default_rng(1)
        self.c = r.standard_normal(3)
        self.g = 0.5 * np.einsum("ni,ij,nj->n", Z, self.K, Z)
        self.rng = r

    def label(self, kappa=KAPPA, sigma=SIGMA, linear=True):
        return (self.X @ self.c if linear else 0.0) + kappa * self.g + sigma * self.rng.standard_normal(N)

    def inputs(self, y):
        return Inputs(self.X, y, self.a, self.J, self.H, self.X[self.a], radial=False)

    def sums(self, y, T=None, nulls=None):
        ok = np.isfinite(y)
        h = [ks.label_fits(self.X, y, ok, self.a, self.Q, self.frozen["halves"][p], CFG) for p in (0, 1)]
        valid = ok[self.a] & np.isfinite(h[0]).all(axis=(0, 1, 3)) & np.isfinite(h[1]).all(axis=(0, 1, 3))
        haar, perm, signs = nulls if nulls is not None else (None, None, [None, None])
        z = [ks.part_sums(self.X, ok, self.a, self.Q, self.frozen["halves"][p], valid, self.frozen["blocks"], h[p],
                          CFG, haar, perm, signs[p], T) for p in (0, 1)]
        return z, h, valid

    def probes(self, y, alpha):
        from curvyprobes.data.surrogates import near_ols
        from curvyprobes.probes.ridge import global_probe

        W = []
        for p in (0, 1):
            rows = np.isfinite(y) & (self.frozen["part"] == p)
            W.append(near_ols(self.X, y[:, None], rows)["beta"][:, 0] if alpha is None
                     else global_probe(self.X[rows], y[rows], alpha)[0])
        return np.stack(W)[:, None, :]

    def split(self, z, W, v=0, keys=("G", "r", "s")):
        """The split over the cross-fits for one variant v (0 full, 1 traceless) from part_sums' sums z."""
        return ks.split_over_combos(stack(z, v, keys[0]), stack(z, v, keys[1])[:, None], stack(z, v, keys[2])[:, None],
                                    W, self.frozen["halvings"], CFG)


def stack(z, v, key):
    """A part_sums array of both parts in variant v, parts first."""
    return np.stack([z[p][key][v] for p in (0, 1)])
