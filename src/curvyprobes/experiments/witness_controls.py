"""The amended ``controls`` stage of the affine witness experiment (spec docs/superpowers/specs/2026-10-20-affine-
witness-design.md, Amendment 1, A1-A3; plan docs/superpowers/plans/2026-10-23-affine-witness-amendment1-plan.md):
per label the v1 operator, probes, fields, scores and identities, plus the within-ball curvature witness f_Q and its
secondaries (f_Q^U, f_Q^V, f_L, f_aff), the misfit-free variance control and the new identities; control A with the
f_Q check; controls B and C (witness_nulls); the calibration rehearsal. Writes controls.json ("protocol":
"amendment1") and scores_pre.npz, or with ``pilot`` only pilot.json (timing and the projected full-run hours)."""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from curvyprobes.experiments import affine_witness as aw
from curvyprobes.experiments import witness_nulls as wn
from curvyprobes.experiments import witness_signflip as sf
from curvyprobes.geometry import witness_local as wl
from curvyprobes.geometry import witness_operator as wo


PROTOCOL = "amendment1"
EXTRA_TIMING_KEYS = ("timing", "setup_s", "pilot_projection")


@dataclass(frozen=True)
class A1Config:
    """Amendment 1's run sizes (A3); ``pilot`` > 0 sets every realisation count to it and writes pilot.json only."""

    n_null_b: int = 500
    pilot: int = 0

    def counts(self) -> wn.Counts:
        if self.n_null_b not in (500, 300):
            raise SystemExit(f"--n-null-b {self.n_null_b}: Amendment 1 allows 500, or 300 under the 24 h rule")
        c = wn.Counts(n_null_b=self.n_null_b, n_null_b_pz=min(200, self.n_null_b))
        if self.pilot > 0:
            p = self.pilot
            c = wn.Counts(n_null_a=p, n_null_b=p, n_null_b_pz=p, n_pos=p, n_power_b=p)
        return c


def _digest(K: Any) -> str:
    h = hashlib.sha256()
    for part in (K.data, K.indices, K.indptr):
        h.update(np.ascontiguousarray(part).tobytes())
    return h.hexdigest()


def fq_setup(ctx: aw.Context, cfg: aw.Config) -> wn.FQ:
    """The f_Q machinery for ctx's label. The calibration ball designs cover every calibration row (synthetic labels are
    finite everywhere); label_fq restricts them to the rows with a finite real label."""
    lo, pr, X = ctx.lo, ctx.pr, ctx.X
    op = lo.op
    Xcal, Xconf = X[pr["cal"]] - lo.mean_X, X[pr["conf"]] - lo.mean_X
    Gamma = wl.level_slope_maps(op)
    resid = lo.y_A - lo.X_A @ ctx.pb["tuned"]["w"] - ctx.pb["tuned"]["b"]
    keep = op.eligible & (ctx.conf_count >= cfg.min_conf)
    return wn.FQ(ctx, Gamma, sf.ResidualMaker(lo.X_A), wl.fq_matrix(op, Gamma, Xcal, ctx.S_cal_all),
                 wl.fq_matrix(op, Gamma, Xconf, lo.S_conf), wl.ball_designs(op, Xcal, ctx.S_cal_all),
                 resid - resid.mean(), keep, np.ascontiguousarray(X[pr["conf"]]), lo.Bdec - lo.B)  # fmt: skip


def label_fq(fq: wn.FQ, X: np.ndarray, y: np.ndarray, cfg: aw.Config) -> Dict[str, Any]:
    """Scores (scaled by their discovery SD), the misfit-free variance, records and the new identities of one label."""
    ctx = fq.ctx
    lo, pr, op = ctx.lo, ctx.pr, ctx.lo.op
    d = op.Q.shape[2]
    kap = float(op.cond[op.eligible].max())
    ls = sf.ls_residual(lo.X_A, lo.y_A)
    r = ls["r"]
    coefs = wl.local_coefs(op, r)[:, :, 0]
    cq = coefs[:, 1 + d :]
    w = ctx.pb["tuned"]["w"]
    fl = aw.fields(lo, w)
    Bb = lo.B @ ls["beta"][1:]
    dls = lo.h - Bb
    p = wo.project(lo.cs["Q"], lo.h, dls)
    cU, cV = wl.coef_from_field(op, p["U"]), wl.coef_from_field(op, p["V"])
    Xcal = X[pr["cal"]] - lo.mean_X
    Xconf = X[pr["conf"]] - lo.mean_X
    full = {"fQ": coefs, "fQU": np.concatenate([np.zeros((len(op.r), 1 + d)), cU], 1),
            "fQV": np.concatenate([np.zeros((len(op.r), 1 + d)), cV], 1)}  # fmt: skip
    out: Dict[str, Any] = {"arrays": {}, "rec": {}, "identities": {}}
    disc = wl.local_scores(op, fq.Gamma, coefs, lo.X_Ac, op.S_A)
    cal = wl.local_scores(op, fq.Gamma, coefs, Xcal, ctx.S_cal_all)
    conf = wl.local_scores(op, fq.Gamma, coefs, Xconf, lo.S_conf)
    on: Dict[str, Tuple[np.ndarray, ...]] = {"fQ": (disc["fQ"], cal["fQ"], conf["fQ"]), "fL": (disc["fL"], cal["fL"], conf["fL"]),
                                             "faff": (disc["faff"], cal["faff"], conf["faff"])}  # fmt: skip
    for k in ("fQU", "fQV"):
        on[k] = tuple(wl.local_scores(op, fq.Gamma, full[k], Xs, S)["fQ"]
                      for Xs, S in ((lo.X_Ac, op.S_A), (Xcal, ctx.S_cal_all), (Xconf, lo.S_conf)))  # fmt: skip
    for k, (fd, fc, fe) in on.items():
        sd = float(np.std(fd))
        scale = sd if sd > 1e-14 else 1.0
        out["rec"][f"{k}_scale"], out["rec"][f"{k}_degenerate"] = scale, sd <= 1e-14
        out["arrays"][f"{k}_cal"], out["arrays"][f"{k}_conf"] = fc / scale, fe / scale
    yc = lo.y_A - lo.mean_y
    fin = np.isfinite(y[pr["cal"]])
    designs = [None if dz is None or not fin[dz[0]].any() else (dz[0][fin[dz[0]]], dz[1][fin[dz[0]]])
               for dz in fq.designs_cal]  # fmt: skip
    ycal = y[pr["cal"]] - lo.mean_y
    out["arrays"]["misfit_var"] = sf.misfit_free_var(designs, wl.local_coefs(op, yc)[:, :, 0], ycal)
    out["arrays"]["beta_ls"] = ls["beta"]
    q = ctx.aff_conf.resid(on["fQ"][2])
    qq = float(q @ q)
    out["rec"].update({
        "rank_affine_A": ls["rank"], "beta_ls_sha256": aw.sha256_array(ls["beta"]),
        "lstsq_rcond": "numpy default (None)", "numpy_version": np.__version__,
        "n_cov_zero_conf": int((conf["n_cov"] == 0).sum()), "n_cov_zero_cal": int((cal["n_cov"] == 0).sum()),
        "n_cov_conf_quantiles": np.quantile(conf["n_cov"], [0.0, 0.5, 1.0]),
        "q_conf_excess_kurtosis": float(np.mean(q**4) / max(np.mean(q**2) ** 2, 1e-300) - 3.0),
        "lev_aug_max_conf": float(np.max(ctx.aff_conf.lev + q**2 / qq)) if qq > 0 else float("nan"),
        "K_Q_sha256": {"cal": _digest(fq.K_cal), "conf": _digest(fq.K_conf)},
    })  # fmt: skip
    idn = out["identities"]
    idn["LS residual QR = lstsq"] = aw._check(np.abs(fq.resid.resid(lo.y_A) - r).max(), 1e-8 * np.abs(lo.y_A).max())
    sc4 = np.linalg.norm(lo.h) + np.linalg.norm(Bb)
    idn["delta(beta_LS) = quadratic block"] = aw._check(
        np.linalg.norm(wl.field_from_coef(op, cq) - dls), 1e3 * aw.EPS * kap * sc4
    )
    rows = np.sort(np.random.default_rng(cfg.w0_seed + 3).choice(len(pr["conf"]), min(2000, len(pr["conf"])),
                                                                  replace=False))  # fmt: skip
    direct = wl.local_scores(op, fq.Gamma, coefs, Xconf[rows], lo.S_conf[:, rows])["fQ"]
    via = np.asarray(fq.K_conf[rows] @ cq.ravel())
    idn["f_Q sparse map = direct"] = aw._check(np.abs(via - direct).max(), 1e-10 * max(np.abs(direct).max(), 1e-300))
    fQU, fQV = np.asarray(fq.K_conf @ cU.ravel()), np.asarray(fq.K_conf @ cV.ravel())
    idn["f_Q = f_Q^U + f_Q^V"] = aw._check(np.abs(fQU + fQV - fq.K_conf @ cq.ravel()).max(),
                                       1e3 * aw.EPS * kap * (np.abs(fQU).max() + np.abs(fQV).max()))  # fmt: skip
    b_fix = lo.h - wo.stacked(wo.apply(op, r[:, None]))[:, 0] - lo.B @ w
    U1, V1 = sf.signflip_fields(op, lo.cs["Q"], r, np.ones((op.n_A, 1)), b_fix)
    sc = np.linalg.norm(lo.h) + np.linalg.norm(lo.B @ w)
    idn["sign flip s = 1 reproduces U, V"] = aw._check(
        max(np.linalg.norm(U1[:, 0] - fl["U"]), np.linalg.norm(V1[:, 0] - fl["V"])), 1e3 * aw.EPS * kap * sc
    )
    return out


def control_a_fq(fq: wn.FQ, w_tuned_mag: np.ndarray, cfg: aw.Config) -> Dict[str, Any]:
    """f_Q on control A's exact affine targets (plan Task 3): (i) the lstsq residual within 100 eps kappa([1, X_A])
    |y0|_inf; (ii) |f_Q(y0)|_inf on confirmation rows within 100 |r|_inf |f_Q(sgn)|_inf, sgn Rademacher on A."""
    lo = fq.ctx.lo
    sv = np.linalg.svd(np.column_stack([np.ones(lo.A.size), lo.X_A]), compute_uv=False)
    kap = float(sv[0] / sv[sv > sv[0] * max(lo.X_A.shape) * aw.EPS][-1])
    _, s, Vt = np.linalg.svd(lo.X_Ac, full_matrices=False)
    keep = s > max(lo.X_Ac.shape) * aw.EPS * s[0]
    D = lo.X_A.shape[1]
    targets = {"tuned_mag_r": w_tuned_mag, "weak_direction": Vt[int(np.flatnonzero(keep)[-1])],
               "random": np.random.default_rng(cfg.w0_seed).normal(0.0, 1.0 / np.sqrt(D), D)}  # fmt: skip
    d = lo.op.Q.shape[2]
    sgn = np.random.default_rng(cfg.w0_seed + 2).choice([-1.0, 1.0], lo.A.size)
    f_sgn = float(np.abs(fq.K_conf @ wl.local_coefs(lo.op, sgn)[:, 1 + d :, 0].ravel()).max())
    out: Dict[str, Any] = {"kappa_affine": kap, "targets": {}}
    ok = True
    for k, w0 in targets.items():
        y0 = 0.3 + lo.X_A @ w0
        r = sf.ls_residual(lo.X_A, y0)["r"]
        rinf = float(np.abs(r).max())
        f = float(np.abs(fq.K_conf @ wl.local_coefs(lo.op, r)[:, 1 + d :, 0].ravel()).max())
        rec = {"resid": aw._check(rinf, 100 * aw.EPS * kap * float(np.abs(y0).max())),
               "fQ": aw._check(f, 100 * rinf * f_sgn)}  # fmt: skip
        out["targets"][k] = rec
        ok = ok and rec["resid"]["ok"] and rec["fQ"]["ok"]
    out["ok"] = bool(ok)
    return out


def controls_stage(X: np.ndarray, labels: Dict[str, np.ndarray], cfg: aw.Config, out: Path,
                   a1: Optional[A1Config] = None, counts: Optional[wn.Counts] = None) -> Dict[str, Any]:  # fmt: skip
    """Stage ``controls`` under Amendment 1. Stops (SystemExit, controls_ok false) on a failed identity, control A, an
    f_Q test-A flag, or control C's pass rule; a test-B flag removes test B. In pilot mode flags never stop.
    ``counts`` replaces the run sizes (tests only)."""
    from curvyprobes.experiments.witness_inference import affine_space, witness_tests
    from curvyprobes.geometry.local_fit import decoder_basis

    t0 = time.monotonic()
    out = Path(out)
    if (out / "controls.json").exists() and json.loads((out / "controls.json").read_text()).get("protocol") != PROTOCOL:
        raise SystemExit(f"{out / 'controls.json'} is a v1 output: rename it and scores_pre.npz to *_v1 first")
    a1 = A1Config() if a1 is None else a1
    cn, pilot = (a1.counts() if counts is None else counts), a1.pilot > 0
    pr = aw.load_prepared(out)
    for k, v in labels.items():
        if np.isfinite(v[pr["conf"]]).any():
            raise SystemExit(f"label {k}: confirmation values are visible to the controls stage")
    rec: Dict[str, Any] = {"protocol": PROTOCOL, "prepare_files": pr["files"], "labels": {}, "identities": {},
                           "control_a": {}, "rehearsal": {}, "rank_sensitivity": {}, "fq": {}, "controls_ok": False,
                           "n_null_b": a1.n_null_b, "timing_keys": list(aw.TIMING_KEYS) + list(EXTRA_TIMING_KEYS)}  # fmt: skip
    timing: Dict[str, Dict[str, float]] = {}

    def finish(name: str, obj: Dict[str, Any]) -> None:
        obj["wall_s"] = time.monotonic() - t0
        aw.write_json(out / name, obj)

    def stop(msg: str) -> None:
        rec["stop"] = msg
        if pilot:
            finish("pilot.json", {"pilot": a1.pilot, "stop": msg, "timing": timing})
        else:
            finish("controls.json", rec)
        raise SystemExit(msg)

    Q, basis = aw.frames(pr["J"]), decoder_basis(pr["J"], pr["Hess"])
    arrays: Dict[str, np.ndarray] = {}
    fqs: Dict[str, wn.FQ] = {}
    pbs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for lab in cfg.labels:
        lo = aw.label_operator(X, labels[lab], pr, Q, basis, cfg, lab)
        pb = aw.probes(lo.X_A, lo.y_A, cfg)
        pbs[lab] = pb
        ctx = aw.control_context(X, labels, cfg, out, lo, pb)
        fq = fq_setup(ctx, cfg)
        fqs[lab] = fq
        op = lo.op
        rec["labels"][lab] = {
            "n_A": op.n_A,
            "eligible": int(op.eligible.sum()),
            "excluded": np.flatnonzero(~op.eligible).tolist(),
            "count_disc": op.count,
            "count_cal": np.asarray(lo.S_cal.sum(1)).ravel(),
            "cond": op.cond,
            "rank": lo.cs["rank"],
            "tol": lo.cs["tol"],
            "spectrum_head_tail": (lo.cs["s"][:3], lo.cs["s"][-3:]),
            "probe_alpha": {k: p["alpha"] for k, p in pb.items()},
            "resid_var_tuned": float(np.var(lo.y_A - lo.X_A @ pb["tuned"]["w"] - pb["tuned"]["b"])),
        }
        idn = aw.identities(lo, pb, cfg.w0_seed + 1)
        lf = label_fq(fq, X, labels[lab], cfg)
        idn.update(lf["identities"])
        rec["identities"][lab] = idn
        rec["fq"][lab] = lf["rec"]
        bad = [k for k, v in idn.items() if not v["ok"]]
        print(f"[witness] {lab}: n_A {op.n_A} eligible {int(op.eligible.sum())} identities {'ok' if not bad else bad}",
              flush=True)  # fmt: skip
        if bad:
            stop(f"identity check failed for {lab}: {bad}")
        for pk in ("tuned", "pub"):
            p = pb[pk]
            fl = aw.fields(lo, p["w"])
            blk = aw.anchor_block(lo, fl, lo.y_A - lo.X_A @ p["w"] - p["b"])
            arrays.update({f"{lab}.{pk}.{k}": v for k, v in blk.items()})
            arrays[f"{lab}.{pk}.w"], arrays[f"{lab}.{pk}.b"] = p["w"], np.array([p["b"]])
            if pk == "tuned":
                sc = aw.scores(lo, fl["U"], fl["delta"], blk["ebar"], X, pr)
                arrays.update({f"{lab}.{k}": sc[k] for k in ("fU_cal", "fU_conf", "fD_cal", "fD_conf", "rbar_cal",
                                                             "rbar_conf")})  # fmt: skip
                rec["labels"][lab].update({k: sc[k] for k in ("fU_scale", "fD_scale", "fU_degenerate", "fD_degenerate",
                                                              "outside_conf", "outside_cal")})  # fmt: skip
                arrays[f"{lab}.U"], arrays[f"{lab}.V"], arrays[f"{lab}.h"] = fl["U"], fl["V"], fl["h"]
        arrays.update({f"{lab}.{k}": v for k, v in lf["arrays"].items()})
        arrays[f"{lab}.spectrum"], arrays[f"{lab}.pi"], arrays[f"{lab}.eligible"] = lo.cs["s"], op.pi, op.eligible
        arrays[f"{lab}.cal_var"] = aw._calvar(lo, labels[lab], pr)
        arrays[f"{lab}.mean_X"], arrays[f"{lab}.mean_y"] = lo.mean_X, np.array([lo.mean_y])
        rs = aw.rank_sensitivity(lo, X, pr, cfg, arrays[f"{lab}.fU_cal"] * rec["labels"][lab]["fU_scale"])
        for mult, v in rs.items():
            arrays[f"{lab}.fU_conf_mult{mult}"] = v.pop("fU_conf")
            v.pop("fU_cal")
        rec["rank_sensitivity"][lab] = rs
        y_cal = labels[lab][pr["cal"]]
        fin = np.isfinite(y_cal)
        aff = affine_space(X[pr["cal"]][fin])
        rec["rehearsal"][lab] = {k: witness_tests(aff, arrays[f"{lab}.{k}_cal"][fin], y_cal[fin])
                                 for k in ("fQ", "fU", "fQU", "fQV", "fL", "faff")}  # fmt: skip
    for lab in cfg.labels:
        lo = fqs[lab].ctx.lo
        ca = aw.control_a(lo, X, pbs["mag_r"]["tuned"]["w"], cfg)
        ca["fQ"] = control_a_fq(fqs[lab], pbs["mag_r"]["tuned"]["w"], cfg)
        ca["ok"] = bool(ca["ok"] and ca["fQ"]["ok"])
        rec["control_a"][lab] = ca
        print(f"[witness] control A {lab}: {'ok' if ca['ok'] else 'FAILED'}", flush=True)
        if not ca["ok"]:
            stop(f"control A failed for {lab}")
    setup_s = time.monotonic() - t0
    cb = wn.control_b(fqs, cfg, cn, timing)
    rec["control_b"] = cb
    if cb["flag_a_fQ"] and not pilot:
        stop("control B test A inflation for f_Q: the noisy affine null rejects too often")
    cc = wn.control_c(fqs["mag_r"], cfg, cn, timing)
    rec["control_c"] = cc
    if pilot:
        full = A1Config().counts()
        finish("pilot.json", {"pilot": a1.pilot, "setup_s": setup_s, "timing": timing,
                              "projected_h": {str(n): wn.projection(setup_s, timing, full, n) for n in (500, 300)}})  # fmt: skip
        print(f"[witness] PILOT_DONE ({time.monotonic() - t0:.0f}s)", flush=True)
        return rec
    if not cc["pass"]:
        stop("control C failed its pass rule (f_Q)")
    rec["test_b"] = "removed" if cb["flag_b"] else "primary"
    if (out / "pilot.json").exists():
        rec["pilot_projection"] = json.loads((out / "pilot.json").read_text()).get("projected_h")
    rec["timing"], rec["setup_s"] = timing, setup_s
    np.savez(str(out / "scores_pre.npz"), allow_pickle=False, **arrays)
    rec["scores_pre_sha256"] = aw.file_digest(out / "scores_pre.npz")
    rec["controls_ok"] = True
    finish("controls.json", rec)
    print(f"[witness] controls ok, test B {rec['test_b']} ({time.monotonic() - t0:.0f}s); CONTROLS_DONE", flush=True)
    return rec
