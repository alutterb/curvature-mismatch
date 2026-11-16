"""Check of the planted-k code against the review's pilot, on numbers that were already seen.

The pilot (an internal review, checks C4 and C10; its inputs are not published) ran independent scratch code on every 8th
anchor. This script runs the repository code on those 64 anchors with the pilot's own labels and prints both sets of
numbers side by side. K2: the pilot's four even and four flip draws (seed 20261116), its global penalty 0.32 and its
full-patch scoring. K1: the 136 pattern labels, against the per-pattern gains the pilot saved in planted.npz. Only
the fold draws differ, so the two should agree to about 0.01. No anchor outside the pilot is touched and nothing
here is a result of the pre-registered run.

    python curvature-experiment/results/planted-k/pilot_check.py <embeddings.npz> <decoder_d16_seed0.pt> [planted.npz]
"""

import argparse
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from curvyprobes.config import prereg_stats
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import planted_k as pk
from curvyprobes.experiments import planted_k1 as k1
from curvyprobes.experiments import planted_k2 as k2
from curvyprobes.experiments import planted_k2_summary as ks
from curvyprobes.geometry.decoder import decoder_geometry
from curvyprobes.geometry.local_fit import ii_frames
from curvyprobes.models.fit import SphereProjectedDecoder
from curvyprobes.probes.panels import knn_panel


PILOT_K2 = {  # Appendix A of the review, check C10: per draw, global alpha = 0.32 and local alpha = 0.01
    "even": ([0.368, 0.577, 0.420, 0.452], [0.511, 0.723, 0.601, 0.656]),
    "flip": ([0.196, 0.450, 0.235, 0.281], [0.523, 0.691, 0.563, 0.573]),
}
PILOT_K2_MEANS = {  # global 100, global 0.32, global 0.001, local 0.01, local 0.316
    "even": [0.072, 0.454, 0.495, 0.623, 0.428],
    "flip": [0.045, 0.290, 0.321, 0.587, 0.391],
}
PILOT_K2_DESCRIPTORS = {"curved": (0.413, 0.326), "not_quadratic": (0.111, 0.395)}  # even, flip


def unit(v):
    return (v - v.mean()) / v.std()


def main():
    np.set_printoptions(precision=3, suppress=True)
    with threadpool_limits(limits=8):
        X = pk.load_embeddings(sys.argv[1], None)
        args = argparse.Namespace(decoder_weights=sys.argv[2], d=16, save_decoder=None)
        model, source = pk.load_decoder(args, X, pk.PlantedConfig())
        print(f"decoder sha256 {source['decoder_sha256']}")
        with torch.no_grad():
            Z = model.encode(torch.as_tensor(X, dtype=torch.float64)).numpy()
        positions = np.arange(0, prereg_stats.N_ANCHORS, 8)
        draw = anchor_indices(X.shape[0], prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, prereg_stats.N_ANCHORS, prereg_stats.ANCHOR_DRAW_SEED)
        anchors = draw["anchor_idx"][positions]
        geo = decoder_geometry(SphereProjectedDecoder(model).eval(), torch.as_tensor(Z[anchors]), forward_mode=True)
        frames = ii_frames(geo["J"], geo["Hess"], geo["image"], radial=True, traceless=False)
        neigh = knn_panel(X, anchors, prereg_stats.K_NEIGHBOURS)["indices"]

        # K2 with the pilot's labels: four B matrices from its stream, flip across the same hyperplane
        rng = np.random.default_rng(20261116)
        Zw = k2.whiten(Z)
        G = rng.standard_normal((4, 16, 16))
        evens = [unit(0.5 * np.einsum("ni,ij,nj->n", Zw, (g + g.T) / 2, Zw)) for g in G]
        flips = [unit(np.sign(Zw[:, 0]) * e) for e in evens]
        linear = [unit(X @ np.random.default_rng(j).standard_normal(X.shape[1])) for j in range(4)]  # our own control draws
        cfg = k2.K2Config(n_draws=4)
        Y = np.stack(evens + flips + linear, axis=1)
        Yfit = np.concatenate([Y, Y], axis=1)
        side = Zw[:, 0] > 0
        Pg = k2.global_oof(X, Yfit, (100.0, 0.32, 1e-3), cfg)
        rows = [k2.k2_at_anchor(X[neigh[i]] - X[anchors[i]], frames["Q"][i], side[neigh[i]] == side[anchors[i]], Y[neigh[i]],
                                Yfit[neigh[i]], Pg[:, neigh[i]], int(positions[i]), cfg) for i in range(len(anchors))]  # fmt: skip
        per = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        P, _ = ks.share_table(per, cfg)  # (scoring, probe, version, kind, draw)
        print("\nK2, full patch, noise-free, the pilot's draws. Captured share per draw: pilot, then this code.")
        for k, kind in enumerate(("even", "flip")):
            print(f"  {kind}: global 0.32  pilot {PILOT_K2[kind][0]}  code {P[0, 1, 0, k]}")
            print(f"  {kind}: local 0.01   pilot {PILOT_K2[kind][1]}  code {P[0, 3, 0, k]}")
            print(f"  {kind}: means over draws (global 100, 0.32, 0.001; local 0.01, 0.316)  pilot {PILOT_K2_MEANS[kind]}  code {P[0, :5, 0, k].mean(-1)}")
            for name, pilot in PILOT_K2_DESCRIPTORS.items():
                print(f"  {kind}: {name}  pilot {pilot[k]}  code {np.median(per[name][:, 0, 4 * k : 4 * k + 4]):.3f}")
        print(f"  linear control (our draws): global 0.32 {P[0, 1, 0, 2].mean():.3f}, global 0.001 {P[0, 2, 0, 2].mean():.3f}  (pilot 0.965, 1.000)")

        # K1 against the pilot's saved per-pattern gains
        if len(sys.argv) > 3:
            pilot = np.load(sys.argv[3])
            cfg1 = k1.K1Config()
            gain = np.stack([k1.k1_at_anchor(X[neigh[i]] - X[anchors[i]], frames["Q"][i], frames["V"][i], frames["s"][i],
                                             int(positions[i]), cfg1)["gain"] for i in range(len(anchors))])  # fmt: skip
            print("\nK1, all out-of-fold points, the pilot's 64 anchors. Pilot (planted.npz), then this code.")
            for a, (alpha, column) in enumerate(zip(cfg1.alphas, (4, 7))):  # the pilot's grid: 0.01 and 0.316
                p = pilot["p1_p768"][:, column]
                corr = np.mean([np.corrcoef(gain[i, a], p[i])[0, 1] for i in range(len(anchors))])
                strong = (np.median(p[:, :16].mean(1)), np.median(gain[:, a, :16].mean(1)))
                weak = (np.median(p[:, 100:].mean(1)), np.median(gain[:, a, 100:].mean(1)))
                print(f"  alpha {alpha:.3g}: 16 strongest {strong[0]:.3f} / {strong[1]:.3f}; 36 weakest {weak[0]:.3f} / {weak[1]:.3f}; "
                      f"per-anchor correlation of the 136 gains {corr:.3f}; mean absolute difference {np.abs(gain[:, a] - p).mean():.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
