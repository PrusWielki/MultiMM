"""Bead-count-independent memory for the post-MD analyses (bin_coords)."""
import numpy as np
import pytest

from multimm import utils, validation
from multimm.utils import bin_coords, mean_pairwise_distance


def _walk(n, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(size=(n, 3)), axis=0)


def test_bin_coords_passthrough_when_small():
    V = _walk(100)
    c, v, idx = bin_coords(V, max_bins=200, values=np.ones(100))
    assert c.shape == (100, 3) and len(idx) == 100 and v.shape == (100,)


def test_bin_coords_shapes_means_and_labels():
    V = np.arange(40, dtype=float).repeat(3).reshape(40, 3)
    track = np.r_[np.ones(10), -np.ones(10), np.zeros(10), np.r_[1, 0, 1, 0, 1, 0, 1, 0, 1, 0]]
    c, v, idx = bin_coords(V, max_bins=4, values=track)
    assert c.shape == (4, 3) and idx.max() == 3
    assert c[0, 0] == pytest.approx(4.5)  # mean of beads 0..9
    assert list(v) == [1, -1, 0, 1]  # unlabelled beads don't dilute; empty bin -> 0


def test_bin_coords_ignores_nan_rows():
    V = _walk(100)
    V[3] = np.nan
    c, _, _ = bin_coords(V, max_bins=10)
    assert np.isfinite(c).all()


def test_mean_pairwise_distance_close_to_exact():
    V = _walk(3000)
    exact = float(np.mean(np.linalg.norm(V[:, None] - V[None], axis=2)))
    approx = mean_pairwise_distance(V, max_beads=600)
    assert approx == pytest.approx(exact, rel=0.1)


def test_validate_compartments_bins_large_structures(monkeypatch, tmp_path):
    n = 600
    # two spatial domains alternating A/B in blocks of 100 beads
    rng = np.random.default_rng(1)
    track = np.repeat([1, -1, 1, -1, 1, -1], 100).astype(float)
    V = rng.normal(size=(n, 3)) * 2 + np.where(track[:, None] > 0, 20.0, -20.0)
    monkeypatch.setattr(validation, "get_coordinates_cif", lambda _p: V)
    monkeypatch.setattr(validation, "MAX_ANALYSIS_BEADS", 60)

    seen = []
    real = validation._coords_to_inv_contact_f32
    monkeypatch.setattr(
        validation, "_coords_to_inv_contact_f32",
        lambda c, eps=1e-3: (seen.append(len(c)), real(c, eps=eps))[1],
    )
    out = validation.validate_compartments("x.cif", track, save_path=None)
    assert seen == [60]
    assert out["pc1_r"] > 0.9
