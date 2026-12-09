"""Section 5 and the abstract: the normal-scaling intervention and the distant-anchor control.

Shares over anchors where t = 1 beats t = 0 for the decoder's bend K_S, from the per-anchor arrays of
09_physics_normal_scaling_*.npz (alpha = 100, paper/records/) and *_alpha_star_*.npz (alpha*); the share where the
anchor's own bending beats a distant anchor's, from the control rows of curvature-experiment/results/geom-control/records/.

"""
from _lib import paper_numbers, rng


def values():
    return [
        ("int.keep.100", rng(paper_numbers.keep_shares(star=False))),
        ("int.keep.star", rng(paper_numbers.keep_shares(star=True))),
        ("int.distant", rng(paper_numbers.distant_shares())),
    ]
