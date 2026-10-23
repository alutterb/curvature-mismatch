"""The reliability tests' fixture: the published code's own smoke run (`probe_facing_split --mode smoke`, its record
written to a temporary path), the same smoke data, anchors, panel and decoder geometry rebuilt as that run builds them
(the decoder refit is deterministic on CPU), and a seeded point partition in two halves."""

import json

import numpy as np
import torch

from curvyprobes import runtime
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import probe_facing_split as pfs
from curvyprobes.fixtures import SMOKE, SMOKE_EPOCHS, load_smoke
from curvyprobes.geometry.decoder import decoder_geometry, geometry_forward_mode, scored_geometry
from curvyprobes.models.fit import fit_decoder
from curvyprobes.probes.panels import knn_panel


class Smoke:
    def __init__(self, tmp):
        record = tmp / "pfs_smoke.jsonl"
        argv = ["--mode", "smoke", "--threads", "4", "--record-path", str(record)]
        runtime.apply_runner_policy(["pfs"] + argv)
        pfs.main(argv)
        self.rows = [json.loads(line) for line in record.read_text().splitlines()]
        cfg = pfs.config_from_args(pfs.build_parser().parse_args(argv))
        data = load_smoke(cfg)
        self.X, self.labels, self.d, self.probe = data["X"], data["labels"], SMOKE["d"], cfg.probe
        self.a = anchor_indices(
            self.X.shape[0],
            cfg.split.split_seed,
            cfg.split.holdout_fraction,
            SMOKE["n_anchors"],
            cfg.anchors.anchor_seed,
        )["anchor_idx"]
        self.panel = knn_panel(self.X, self.a, SMOKE["k"])
        ks = [kk for kk in cfg.anchors.multiscale_ks if kk <= SMOKE["k"]]
        self.Z_radii = (
            self.panel["log_knn_radius"],
            np.column_stack([np.log(self.panel["distances"][:, kk - 1]) for kk in ks]),
        )
        fit = fit_decoder(
            self.X,
            self.d,
            self.X.shape[1],
            SMOKE_EPOCHS,
            device=cfg.device,
            ae=cfg.ae,
            split=cfg.split,
            projection=cfg.geometry.projection,
        )
        with torch.no_grad():
            z_anchor = fit["model"].encode(fit["x64"][torch.as_tensor(self.a, dtype=torch.long)])
        self.geo = scored_geometry(
            decoder_geometry(fit["curvature_model"], z_anchor, forward_mode=geometry_forward_mode(cfg.device)),
            cfg.device,
        )
        n = self.X.shape[0]
        self.part = np.zeros(n, dtype=np.int64)
        self.part[np.random.default_rng(0).permutation(n)[n // 2 :]] = 1
