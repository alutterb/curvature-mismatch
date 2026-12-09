"""Section 2 and Appendix A, validation on a known surface.

The sphere fixture (09_instrument_adjudication.jsonl, CPU run): the decoder's in-sphere trace against the true one.
The full tensor K_S (curvature-experiment/results/tensor-fidelity/records/full_noise{0,025}.jsonl, made on a GPU by
runners/10_tensor_fidelity_run.py): median tensor cosine per label, without noise and with isotropic off-surface
noise of noise_frac times the median patch radius. Mean curvature's sign: the true in-sphere trace against local R^2 on
the fixture at two samplings (09_fixture_probe_facing_split.jsonl, gamma), and the decoder's on galaxies at d = 16 and
20 (09_physics_probe_facing_split.jsonl, magnitude).

"""
from _lib import CE, RECORDS, env, jsonl, num, of_kind, rng


TF = CE / "tensor-fidelity" / "records"


def values():
    ours = next(r for r in jsonl(RECORDS / "09_instrument_adjudication.jsonl")
                if r.get("instrument") == "ours_H_tan" and r.get("noise") == "0")
    s, fx = ours["scores"], ours["fixture"]
    env0, env1 = env(TF / "full_noise0.jsonl"), env(TF / "full_noise025.jsonl")
    res0 = of_kind(TF / "full_noise0.jsonl", "result")
    sampling = {(r["gamma"], r["label"]): r["partials"]["exact_H_tan"]["partial"]
                for r in of_kind(RECORDS / "09_fixture_probe_facing_split.jsonl", "result")}
    latent = {r["d"]: r["columns"]["H_tan_norm"]["multiscale"]["partial"]
              for r in of_kind(RECORDS / "09_physics_probe_facing_split.jsonl", "result")
              if r["label"] == "mag_r" and r["d"] in (16, 20)}
    return [
        ("s2.direction", num(s["direction_median_cosine"])),
        ("s2.magnitude", num(s["magnitude_median_ratio"])),
        ("s2.rank", num(s["rank_spearman_rho"])),
        ("s2.fixture", f"D = {ours['D']}, d = {ours['d']}, n = {ours['n']}, k = {ours['k']}, "
                       f"anchors = {ours['n_anchors']}, bump amplitude a = {fx['a']}, {len(fx['bump_widths'])} bumps"),
        *((f"s2.tensor.{f}", rng(r["cos_pf_tan_p50"] for r in of_kind(TF / f"{f}.jsonl", "result")))
          for f in ("full_noise0", "full_noise025")),
        ("s2.tensor.setup", f"{len(res0)} labels, d = {env0['cfg']['d']}, n = {res0[0]['n']}, "
                            f"noise_frac = {env1['noise_frac']}, device = {env0['device']}"),
        ("s2.meancurv.sampling", "; ".join(f"gamma {g:+.1f} {lab} {v:+.4f}" for (g, lab), v in sampling.items())),
        ("s2.meancurv.latent", "; ".join(f"d = {d} magnitude {latent[d]:+.4f}" for d in sorted(latent))),
    ]
