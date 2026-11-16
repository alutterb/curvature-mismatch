"""Controls B and C of the affine witness experiment under Amendment 1 (spec docs/superpowers/specs/2026-10-20-affine-
witness-design.md, A3; plan docs/superpowers/plans/2026-10-23-affine-witness-amendment1-plan.md, D12-D14): noisy affine
nulls for test A on f_Q and f_U and for the sign-flip test B, and the positive control with its test-B power check.
Conditions 0-2 draw their labels exactly as v1 (affine_witness._null_labels, the same streams); every new block draws
from streams v1 never used."""

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from curvyprobes.experiments import affine_witness as aw
from curvyprobes.experiments import witness_signflip as sf
from curvyprobes.experiments.witness_inference import binomial_flag, local_outcomes, witness_test
from curvyprobes.geometry import witness_local as wl
from curvyprobes.geometry import witness_operator as wo


# condition index -> (name, label, noise); indices 0-2 are v1's, the rest new (plan D12)
CONDITIONS: Dict[int, Tuple[str, str, str]] = {
    0: ("homoskedastic", "mag_r", "homoskedastic"),
    1: ("pc1", "mag_r", "pc1"),
    2: ("fu2", "mag_r", "fu2"),
    3: ("fq2", "mag_r", "fq2"),
    4: ("emp", "mag_r", "emp"),
    5: ("photo_z_homoskedastic", "photo_z", "homoskedastic"),
    6: ("photo_z_emp", "photo_z", "emp"),
}
TEST_A_CONDITIONS = tuple(CONDITIONS)
TEST_B_CONDITIONS = (0, 1, 2, 4, 6)
LEVEL_A = (0.00625, 0.00625)


@dataclass
class FQ:
    """One label's f_Q machinery on top of its v1 Context: the level-and-slope maps, the least-squares residual
    maker, K_Q on all calibration and confirmation rows, the calibration ball designs, and the residual pool."""

    ctx: aw.Context
    Gamma: np.ndarray
    resid: sf.ResidualMaker
    K_cal: Any
    K_conf: Any
    designs_cal: List[Optional[Tuple[np.ndarray, np.ndarray]]]
    pool: np.ndarray  # centred discovery residuals of w_tuned (the emp condition)
    keep: np.ndarray  # eligible anchors with >= min_conf confirmation rows (all synthetic labels are finite)
    X_conf: np.ndarray  # the confirmation rows' features, contiguous
    D_op: np.ndarray  # B_dec - B, so c_op = D_op w


def fq_coefs(fq: FQ, yA: np.ndarray) -> np.ndarray:
    """c^q (b, m) of the least-squares discovery residual of yA."""
    op = fq.ctx.lo.op
    d = op.Q.shape[2]
    return np.asarray(wl.local_coefs(op, fq.resid.resid(yA))[:, 1 + d :, 0])


def _noise_fq2(fq: FQ, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """fq2: homoskedastic discovery noise, then calibration and confirmation noise variance ~ f_Q^2 of that draw."""
    ctx = fq.ctx
    lo, pr = ctx.lo, ctx.pr
    y0 = ctx.X @ ctx.pb["tuned"]["w"]
    out = {"A": y0[lo.A] + aw._noise(ctx, "homoskedastic", rng, lo.A.size, lo.A)}
    c = fq_coefs(fq, out["A"]).ravel()
    for part, K in (("cal", fq.K_cal), ("conf", fq.K_conf)):
        rows = pr[part]
        out[part] = y0[rows] + aw._noise(ctx, "fu2", rng, rows.size, rows, np.asarray(K @ c))
    return out


def null_labels(fq: FQ, noise: str, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Synthetic labels y0 + eps on A, calibration and confirmation rows, y0 = X w_tuned of the context's label."""
    if noise in ("homoskedastic", "pc1", "fu2"):
        return aw._null_labels(fq.ctx, noise, rng)
    if noise == "fq2":
        return _noise_fq2(fq, rng)
    ctx = fq.ctx
    y0 = ctx.X @ ctx.pb["tuned"]["w"]
    rows = {"A": ctx.lo.A, "cal": ctx.pr["cal"], "conf": ctx.pr["conf"]}
    return {k: y0[v] + rng.choice(fq.pool, v.size, replace=True) for k, v in rows.items()}


def test_a_scores(fq: FQ, yA: np.ndarray, yconf: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """Test A on f_Q and on f_U for one target (scale-free, so unscaled scores)."""
    f = np.asarray(fq.K_conf @ fq_coefs(fq, yA).ravel())
    tq = witness_test(fq.ctx.aff_conf, f, yconf, LEVEL_A[0], LEVEL_A[1], check_lstsq=False)
    return {"fQ": tq, "fU": aw.test_a_once(fq.ctx, yA, yconf, LEVEL_A)}


def test_b_once(fq: FQ, labs: Dict[str, np.ndarray], cfg: aw.Config, key: Tuple[int, ...], R: int) -> Dict[str, Any]:
    """The sign-flip test B on synthetic labels (plan D13): w_tuned refit on the synthetic discovery labels, its anchor
    terms, calibration variance and misfit-free variance from the synthetic calibration labels, local R^2 from the
    synthetic confirmation labels, then signflip_test."""
    from curvyprobes.experiments.linear_floor import RIDGE_GRID, ridge_cv

    ctx = fq.ctx
    lo = ctx.lo
    op = lo.op
    t = ridge_cv(lo.X_A, labs["A"], RIDGE_GRID, cfg.ridge_folds, cfg.ridge_seed)
    mean_y = float(labs["A"].mean())
    yc = labs["A"] - mean_y
    h = wo.stacked(wo.apply(op, yc[:, None]))[:, 0]
    m = op.G2.shape[1]
    c_op_norm = aw.per_anchor_norm(fq.D_op @ t["w"], op.pi, m)
    N = wo.noise_energy(lo.P2, op.pi, op.n_A, labs["A"] - lo.X_A @ t["w"] - t["b"])
    calvar = local_outcomes(ctx.S_cal_all, np.zeros(ctx.pr["cal"].size), labs["cal"])["var"]
    v = sf.misfit_free_var(fq.designs_cal, wl.local_coefs(op, yc)[:, :, 0], labs["cal"] - mean_y)
    e_conf = labs["conf"] - fq.X_conf @ t["w"] - t["b"]
    r2 = local_outcomes(lo.S_conf, e_conf, labs["conf"])["r2"]
    r = fq.resid.resid(labs["A"])
    b_fix = h - wo.stacked(wo.apply(op, r[:, None]))[:, 0] - lo.B @ t["w"]
    Z = np.column_stack([ctx.Z_fixed, calvar, ctx.conf_count, c_op_norm, N, v])
    out = sf.signflip_test(op, lo.cs["Q"], r, b_fix, Z, r2, fq.keep, R, key)
    return {k: out[k] for k in ("rho", "p", "reject", "n_nan")}


@dataclass
class Counts:
    n_null_a: int = 2000
    n_null_b: int = 500
    n_null_b_pz: int = 200
    n_pos: int = 200
    n_power_b: int = 200
    R: int = 500
    pos_levels: Tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
    power_b_levels: Tuple[float, ...] = (0.1, 0.3)

    def null_b(self, cond: int) -> int:
        return self.n_null_b_pz if CONDITIONS[cond][1] == "photo_z" else self.n_null_b


def _timed(timing: Dict[str, Dict[str, float]], name: str, n: int, fn: Callable[[int], None]) -> None:
    t0 = time.monotonic()
    for i in range(n):
        fn(i)
    s = time.monotonic() - t0
    timing[name] = {"n": n, "s": s, "s_per": s / max(n, 1)}


def control_b(fqs: Dict[str, FQ], cfg: aw.Config, cn: Counts, timing: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Test A on f_Q and f_U (cn.n_null_a per condition) and the sign-flip test B (cn.null_b per condition)."""
    zc = aw.norm_ppf(0.975)
    out: Dict[str, Any] = {"test_a": {"fQ": {}, "fU": {}}, "test_b": {}}
    for ci in TEST_A_CONDITIONS:
        name, lab, noise = CONDITIONS[ci]
        fq = fqs[lab]
        out.setdefault("sigma_by_label", {})[lab] = fq.ctx.sigma
        if lab == "mag_r":
            out["sigma"] = fq.ctx.sigma  # v1's scalar: the mag_r noise scale of the train_norm_large reference
        k05 = {"fQ": 0, "fU": 0}
        kp = {"fQ": 0, "fU": 0}
        U2: List[float] = []

        def one_a(r: int, fq: FQ = fq, noise: str = noise, ci: int = ci) -> None:
            labs = null_labels(fq, noise, aw.rng_b(cfg, ci, 0, r))
            for sc, t in test_a_scores(fq, labs["A"], labs["conf"]).items():
                k05[sc] += int(abs(t["alpha"]) > zc * t["se_hc3"]) if not t["degenerate"] else 0
                kp[sc] += int(t["L_lo"] > 0)
                if sc == "fU":
                    U2.append(t["U2"])

        _timed(timing, f"control_b.test_a.{name}", cn.n_null_a, one_a)
        for sc in ("fQ", "fU"):
            rec: Dict[str, Any] = {"rate05": binomial_flag(k05[sc], cn.n_null_a, 0.05),
                                   "rate_primary": binomial_flag(kp[sc], cn.n_null_a, LEVEL_A[1])}  # fmt: skip
            if sc == "fU":
                rec.update({"mean_U2": float(np.mean(U2)), "U2_p95": float(np.quantile(U2, 0.95))})
            out["test_a"][sc][name] = rec
        if name == "homoskedastic":
            out["U2_homoskedastic_p95"] = float(np.quantile(U2, 0.95))
        print(f"[witness] control B test A {name}: fQ rate05 {out['test_a']['fQ'][name]['rate05']['rate']:.3f} "
              f"primary {out['test_a']['fQ'][name]['rate_primary']['rate']:.4f}", flush=True)  # fmt: skip
    for ci in TEST_B_CONDITIONS:
        name, lab, noise = CONDITIONS[ci]
        fq = fqs[lab]
        n = cn.null_b(ci)
        kb = [0]
        ps: List[float] = []

        def one_b(r: int, fq: FQ = fq, noise: str = noise, ci: int = ci) -> None:
            res = test_b_once(fq, null_labels(fq, noise, aw.rng_b(cfg, ci, 2, r)), cfg, (ci, r), cn.R)
            kb[0] += int(res["reject"])
            ps.append(res["p"])

        _timed(timing, f"control_b.test_b.{name}", n, one_b)
        out["test_b"][name] = {**binomial_flag(kb[0], n, sf.LEVEL), "p_values": ps}
        print(f"[witness] control B test B {name}: rate {kb[0] / max(n, 1):.3f}", flush=True)
    out["flag_a_fQ"] = any(v[k]["flag"] for v in out["test_a"]["fQ"].values() for k in ("rate05", "rate_primary"))
    out["flag_a_fU"] = any(v[k]["flag"] for v in out["test_a"]["fU"].values() for k in ("rate05", "rate_primary"))
    out["flag_b"] = any(v["flag"] for v in out["test_b"].values())
    return out


def control_c(fq: FQ, cfg: aw.Config, cn: Counts, timing: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Positive control on mag_r's operator: m = c (s1^2 - mean) at each floor level; (12) and noiseless efficiency for
    f_Q (pass rule) and f_U (reported); detection of L_lo > 0 over cn.n_pos realisations (v1's rng_c streams); test-B
    detection at cn.power_b_levels over cn.n_power_b realisations."""
    ctx = fq.ctx
    lo, pr = ctx.lo, ctx.pr
    q0 = ctx.s1**2

    def oracle(rows: np.ndarray, m: np.ndarray) -> float:
        Phi = np.column_stack([np.ones(rows.size), ctx.X[rows]])
        return float(np.mean((m - Phi @ np.linalg.lstsq(Phi, m, rcond=None)[0]) ** 2))

    G1 = oracle(lo.A, q0[lo.A] - q0[lo.A].mean())
    out: Dict[str, Any] = {"levels": [], "test_b_power": []}
    ok = True
    for li, lv in enumerate(cn.pos_levels):
        c = float(np.sqrt(lv * ctx.sigma**2 / G1))
        m = c * (q0 - q0[lo.A].mean())
        orc = {k: oracle(rows, m[rows]) for k, rows in (("disc", lo.A), ("cal", pr["cal"]), ("conf", pr["conf"]))}
        t0 = test_a_scores(fq, m[lo.A], m[pr["conf"]])
        rec: Dict[str, Any] = {"floor_target": lv, "c": c, "oracle_by_split": orc}
        for sc, t in t0.items():
            rec[sc] = {"eq12_ok": bool(t["L_hat"] <= orc["conf"] * (1 + 1e-10) + 1e-300),
                       "efficiency": t["L_hat"] / orc["conf"] if orc["conf"] > 0 else 0.0}  # fmt: skip
        det = {"fQ": 0, "fU": 0}

        def one(r: int, m: np.ndarray = m, li: int = li) -> None:
            rg = aw.rng_c(cfg, li, r)
            yA = m[lo.A] + ctx.sigma * rg.standard_normal(lo.A.size)
            yconf = m[pr["conf"]] + ctx.sigma * rg.standard_normal(pr["conf"].size)
            for sc, t in test_a_scores(fq, yA, yconf).items():
                det[sc] += int(t["L_lo"] > 0)

        _timed(timing, f"control_c.level.{lv}", cn.n_pos, one)
        for sc in ("fQ", "fU"):
            fl = binomial_flag(det[sc], cn.n_pos, 0.5)
            rec[sc].update({"detect_rate": det[sc] / max(cn.n_pos, 1), "cp": (fl["cp_lo"], fl["cp_hi"])})
        ok = ok and rec["fQ"]["eq12_ok"] and rec["fQ"]["efficiency"] > 0
        out["levels"].append(rec)
        print(f"[witness] control C level {lv}: fQ efficiency {rec['fQ']['efficiency']:.3f} detect "
              f"{det['fQ']}/{cn.n_pos}; fU {rec['fU']['efficiency']:.3f} {det['fU']}/{cn.n_pos}", flush=True)  # fmt: skip
        if lv in cn.power_b_levels:
            kb = [0]

            def one_b(r: int, m: np.ndarray = m, li: int = li) -> None:
                rg = np.random.default_rng(np.random.SeedSequence(cfg.seed_c, spawn_key=(li, 1, r)))
                labs = {k: m[rows] + ctx.sigma * rg.standard_normal(rows.size)
                        for k, rows in (("A", lo.A), ("cal", pr["cal"]), ("conf", pr["conf"]))}  # fmt: skip
                kb[0] += int(test_b_once(fq, labs, cfg, (100 + li, r), cn.R)["reject"])

            _timed(timing, f"control_c.test_b.{lv}", cn.n_power_b, one_b)
            fl = binomial_flag(kb[0], cn.n_power_b, 0.5)
            out["test_b_power"].append({"floor_target": lv, "detect_rate": kb[0] / max(cn.n_power_b, 1),
                                        "cp": (fl["cp_lo"], fl["cp_hi"])})  # fmt: skip
            print(f"[witness] control C test B level {lv}: detect {kb[0]}/{cn.n_power_b}", flush=True)
    out["pass"] = bool(ok)
    good = [r["floor_target"] for r in out["levels"] if r["fQ"]["detect_rate"] >= cfg.power_threshold]
    out["smallest_detected_level"] = min(good) if good else None
    out["power_poor_at"] = [r["floor_target"] for r in out["levels"] if r["fQ"]["detect_rate"] < cfg.power_threshold]
    top = [r for r in out["test_b_power"] if r["floor_target"] == max(cn.power_b_levels)]
    out["test_b_power_poor"] = bool(top and top[0]["detect_rate"] < cfg.power_threshold)
    return out


def projection(setup_s: float, timing: Dict[str, Dict[str, float]], full: Counts, n_null_b: int) -> float:
    """Projected hours of a full run: setup plus every block's seconds per realisation times its full count."""
    total = setup_s
    for name, t in timing.items():
        if name.startswith("control_b.test_a."):
            n = full.n_null_a
        elif name.startswith("control_b.test_b."):
            n = full.n_null_b_pz if "photo_z" in name else n_null_b
        elif name.startswith("control_c.level."):
            n = full.n_pos
        else:
            n = full.n_power_b
        total += t["s_per"] * n
    return total / 3600.0
