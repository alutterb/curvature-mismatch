"""Section 2 and Appendix A, validation on a known surface.

The sphere fixture (09_instrument_adjudication.jsonl, CPU run): the decoder's in-sphere trace against the true one.
The full tensor K_S (curvature-experiment/results/tensor-fidelity/records/full_noise{0,025}.jsonl, made on a GPU by
runners/10_tensor_fidelity_run.py): median tensor cosine per label, without noise and with isotropic off-surface
noise of noise_frac times the median patch radius. Mean curvature's sign: the true in-sphere trace against local R^2 on
the fixture at two samplings (09_fixture_probe_facing_split.jsonl, gamma), and the decoder's on galaxies at d = 16 and
20 (09_physics_probe_facing_split.jsonl, magnitude).
"""
from _lib import CE, RECORDS, jsonl, num, rng

TF = CE / "tensor-fidelity" / "records"


def values():
    rows = jsonl(RECORDS / "09_instrument_adjudication.jsonl")
    ours = next(r for r in rows if r.get("instrument") == "ours_H_tan" and r.get("noise") == "0")
    s, fx = ours["scores"], ours["fixture"]
    out = [("s2.direction", num(s["direction_median_cosine"])), ("s2.magnitude", num(s["magnitude_median_ratio"])),
           ("s2.rank", num(s["rank_spearman_rho"])),
           ("s2.fixture", f"D = {ours['D']}, d = {ours['d']}, n = {ours['n']}, k = {ours['k']}, "
                          f"anchors = {ours['n_anchors']}, bump amplitude a = {fx['a']}, "
                          f"{len(fx['bump_widths'])} bumps")]
    full = {}
    for f in ("full_noise0", "full_noise025"):
        rs = jsonl(TF / f"{f}.jsonl")
        env = next(r for r in rs if r.get("row") == "environment")
        res = [r for r in rs if r.get("row") == "result"]
        full[f] = (env, res)
        out.append((f"s2.tensor.{f}", rng(r["cos_pf_tan_p50"] for r in res)))
    env0, res0 = full["full_noise0"]
    env1, _ = full["full_noise025"]
    out += [("s2.tensor.setup", f"{len(res0)} labels, d = {env0['cfg']['d']}, n = {res0[0]['n']}, "
                                f"noise_frac = {env1['noise_frac']}, device = {env0['device']}")]
    fixture = {(r["gamma"], r["label"]): r["partials"]["exact_H_tan"]["partial"]
               for r in jsonl(RECORDS / "09_fixture_probe_facing_split.jsonl") if r.get("row") == "result"}
    out.append(("s2.meancurv.sampling", "; ".join(f"gamma {g:+.1f} {lab} {v:+.4f}" for (g, lab), v in fixture.items())))
    galaxy = {r["d"]: r["columns"]["H_tan_norm"]["multiscale"]["partial"]
              for r in jsonl(RECORDS / "09_physics_probe_facing_split.jsonl")
              if r.get("row") == "result" and r.get("label") == "mag_r" and r["d"] in (16, 20)}
    out.append(("s2.meancurv.latent", "; ".join(f"d = {d} magnitude {v:+.4f}" for d, v in sorted(galaxy.items()))))
    return out
