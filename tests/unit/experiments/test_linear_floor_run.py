"""experiments/linear_floor.py: run_label end to end on the smoke fixture (the global split, both sides, the
predictors and the geometry test), and its stop on blocks that are not ksplit's."""

import numpy as np
import pytest
from _floor_fixture import Floor

from curvyprobes.experiments import linear_floor as lf


@pytest.fixture(scope="module")
def fl(tmp_path_factory):
    return Floor(tmp_path_factory.mktemp("floorrun"))


def test_run_label_end_to_end(fl):
    stages = []
    row, arrays = lf.run_label(
        fl.X,
        fl.y,
        fl.a,
        fl.panel,
        fl.geo,
        fl.frozen,
        "photo_z",
        0.001,
        fl.cfg,
        fl.anchor_labels,
        fl.dist10,
        32,
        curve=False,
        partial=lambda stage, rec: stages.append((stage, sorted(rec))),
    )
    assert stages == [  # plan review F3: partial records after the global split and after each side
        ("global", ["global", "label"]),
        ("side0", ["global", "label", "side0"]),
        ("side1", ["global", "label", "side0", "side1"]),
    ]
    assert set(row["geometry"]["tests"]) == set(lf.PREDICTORS)
    prim = row["geometry"]["tests"][lf.PRIMARY]
    assert prim["primary"] and prim["q"] == list(lf.PRIMARY_Q) and np.isfinite(prim["delta_rho"])
    assert row["geometry"]["tests"]["K_star"]["q"] == list(lf.EXPLORATORY_Q)
    assert row["local"]["gate"]["n_anchors"] > 50 and 0 < row["local"]["overlap_same_part"] < 1
    assert len(row["local"]["by_redshift"]["G"]) == 5 and sum(row["local"]["by_redshift"]["n"]) > 50
    other, _ = lf.run_label(
        fl.X,
        fl.y,
        fl.a,
        fl.panel,
        fl.geo,
        fl.frozen,
        "stellar_mass",
        0.1,
        fl.cfg,
        fl.anchor_labels,
        fl.dist10,
        32,
        curve=False,
    )
    assert other["geometry"]["primary"]["reading"] == "exploratory label: not read"
    assert not other["geometry"]["tests"][lf.PRIMARY]["primary"]
    assert row["geometry"]["primary"]["reading"] in (
        "not interpretable: local floor not reliably measured",
        "adds held-out information about the floor",
        "no added value",
        "inconclusive",
    )
    assert arrays["P0_pred"].shape == (fl.a.size, len(lf.PREDICTORS)) and arrays["side1_G"].shape == (fl.a.size,)
    with pytest.raises(SystemExit, match="not ksplit's 8 blocks"):
        lf.run_label(
            fl.X,
            fl.y,
            fl.a,
            fl.panel,
            fl.geo,
            {**fl.frozen, "blocks": np.zeros(fl.a.size, dtype=int)},
            "photo_z",
            0.001,
            fl.cfg,
            fl.anchor_labels,
            fl.dist10,
            32,
            curve=False,
        )
