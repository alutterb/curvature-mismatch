"""third_party/effdim_estimators.py: the five functions are byte-for-byte copies of EffDim's
src/effdim/geometry.py (blob a9b907643a7d88d8832a689f06332c2b2780c7fb at EffDim c1d47d9)."""
import hashlib
import inspect

from curvyprobes.third_party import effdim_estimators as ee

# sha256 of inspect.getsource() of each function in the EffDim blob, recorded on 2026-10-05.
EFFDIM_SOURCE_SHA256 = {
    "compute_knn_distances": "6a686e33dbc521f5298a03b26b7a23b596dfb4976fe4e35637bd1e6df7cd8ab8",
    "mle_dimensionality": "1b360aca8504d7d341470144b4f33411eaf4aa7fe5ecc7bf2183a352f9789bfe",
    "two_nn_dimensionality": "9c4215f2bc09e8c92e4a1cf07538c997bdd4bfd09df35057c02edd39d1bb64a6",
    "tle_dimensionality": "b8a1976a0e4c2ffdfed83637dcc0dd5b0a3b73a176d718190aead38e021e25e4",
    "mind_mlk_dimensionality": "22073992b4a243555c64b2627e5be4e90fc7ef56c21ad7dcff22e70057a3642b",
}


def test_sources_match_the_effdim_blob():
    got = {n: hashlib.sha256(inspect.getsource(getattr(ee, n)).encode()).hexdigest() for n in EFFDIM_SOURCE_SHA256}
    assert got == EFFDIM_SOURCE_SHA256


def test_intrinsic_dim_uses_the_copy():
    from sweep import intrinsic_dim
    for n in EFFDIM_SOURCE_SHA256:
        assert getattr(intrinsic_dim, n).__module__ == "curvyprobes.third_party.effdim_estimators"
