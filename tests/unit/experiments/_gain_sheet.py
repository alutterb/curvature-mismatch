"""The nonlinear-gain test sheet: ksplit's synthetic sheet (Test 1's positive-control sheet, one normal direction)
with Test 1's 10-neighbour graph added to its panel (for the density baseline), the a/b sub-split, and three labels:
a planted local curvature component in a third of 16 cells (a quadratic bump in a smooth window, its amplitude
varying by cell) with extra label noise in another third (residual size that no readout can learn); a uniform
curvature everywhere; and a linear label plus noise (a pure-noise curvature feature)."""
import numpy as np
from _split_sheet import Sheet

from curvyprobes.data.surrogates import knn_indices
from curvyprobes.experiments import nonlinear_gain as ng

CFG = ng.Config(n_landmarks=400, gamma_c=(0.25, 1.0, 4.0), lam_k=(-6, -4, -2, 0), n_cv_folds=3, n_pairs=500,
                min_target=40, n_boot=100, n_perm=20, n_radius_bins=4, n_blocks=16)
KAPPA, SIGMA, LIN, NOISE, UNIFORM = 60.0, 0.002, 1.0, 0.6, 5.0


CELL = 0.4  # a 4 x 4 grid of cells over [-0.8, 0.8]^2, each cell planted, noisy or plain


class GainSheet(Sheet):
    def __init__(self, seed=0):
        super().__init__(seed)
        self.panel["knn"] = knn_indices(self.X, 10)
        self.sub = ng.freeze_subsplit(self.frozen["part"], CFG)
        r = np.random.default_rng(100 + seed)
        self.kind = r.permutation(np.arange(16) % 3)  # 0 plain, 1 planted curvature, 2 extra noise
        self.amp = r.uniform(0.5, 1.5, 16)
        self.cell, self.centre, self.window = self._cells(self.Z)
        self.planted = self.kind[self.cell[self.a]] == 1
        self.noisy = self.kind[self.cell[self.a]] == 2

    def _cells(self, Z):
        ij = np.floor((Z + 0.8) / CELL).astype(int)
        inside = ((ij >= 0) & (ij < 4)).all(axis=1)
        cell = np.where(inside, ij[:, 0] * 4 + ij[:, 1].clip(0, 3), -1)
        centre = -0.8 + CELL * (ij + 0.5)
        dz = Z - centre
        window = np.where(inside, (np.cos(np.pi * dz / CELL) ** 2).prod(axis=1), 0.0)
        cell[~inside] = 0
        return cell, centre, window

    def planted_label(self, sigma=SIGMA, noise_sd=NOISE):
        """A linear part, a quadratic bump in each planted cell, extra noise in each noisy cell (residual size that no
        readout can learn) and noise. The linear part is the sheet's c.x at full size: the readout builds on the tuned
        alpha* probe (rule change C1), so the alpha = 100 probe's shrinkage gives the kernel nothing to take. Against
        that linear part the bumps need KAPPA = 60 to clear the headroom gate (at KAPPA = 5 the kernel's global gain
        was 0.0000-0.0004 in some direction for every seed 0-3)."""
        y = LIN * (self.X @ self.c) + sigma * self.rng.standard_normal(self.X.shape[0])
        dz = self.Z - self.centre
        k = self.kind[self.cell]
        amp = self.amp[self.cell] * self.window
        bump = 0.5 * np.einsum("ni,ij,nj->n", dz, self.K, dz) / CELL**2
        y += np.where(k == 1, KAPPA * amp * bump, 0.0)
        y += np.where(k == 2, noise_sd * amp * self.rng.standard_normal(y.size), 0.0)
        return y
    def uniform_label(self, sigma=SIGMA):
        """The same small linear part and the same curvature everywhere (z^T K z / 2 at the bumps' scale)."""
        return LIN * (self.X @ self.c) + UNIFORM * self.g / CELL**2 * 0.1 + sigma * self.rng.standard_normal(self.X.shape[0])

    def linear_label(self, sigma=0.05):
        return self.X @ self.c + sigma * self.rng.standard_normal(self.X.shape[0])
