"""Fast checks that do not need Voreen or patient data.

Run with ``pytest -q`` from the repository root. These are sanity checks on
the parts that are easy to break silently: the anchor, the crop, the graph
measures and the fold structure. They are not a substitute for the phantom
sweeps in ``scripts/04_validate.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torcula import mask, measures, models, phantoms, stats  # noqa: E402
from torcula.labels import L_SSS, L_STRAIGHT, L_TRANS        # noqa: E402


# --------------------------------------------------------------------------
# phantoms and cropping
# --------------------------------------------------------------------------
@pytest.mark.parametrize("phenotype", ["confluent", "SS_divergent",
                                       "SSS_divergent", "circular",
                                       "trifurcated"])
def test_phantom_has_all_three_labels(phenotype):
    labels, _ = phantoms.synthetic_confluence(phenotype=phenotype, spacing=0.8)
    for value in (L_STRAIGHT, L_SSS, L_TRANS):
        assert (labels == value).sum() > 100, f"{phenotype} is missing label {value}"


def test_crop_anchors_on_the_sss_apex():
    labels, spacing = phantoms.synthetic_confluence("confluent", spacing=0.8)
    crop = mask.crop_from_array(labels, spacing)
    assert crop is not None
    assert crop.anchor_mode == 1.0, "a healthy SSS should not trigger the fallback"
    # the anchor should sit inside the cropped volume, not on its edge
    assert np.all(crop.confluence > 2)
    assert np.all(crop.confluence < np.array(crop.union.shape) - 2)


def test_crop_falls_back_without_an_sss():
    labels, spacing = phantoms.synthetic_confluence("confluent", spacing=0.8)
    labels[labels == L_SSS] = 0
    crop = mask.crop_from_array(labels, spacing)
    assert crop is not None
    assert crop.anchor_mode == 2.0


def test_crop_returns_none_for_an_empty_volume():
    empty = np.zeros((40, 40, 40), np.uint8)
    assert mask.crop_from_array(empty, np.array([0.8, 0.8, 0.8])) is None


def test_keep_large_never_empties_a_nonempty_mask():
    m = np.zeros((20, 20, 20), bool)
    m[5:7, 5:7, 5:7] = True          # 8 voxels, far below the threshold
    assert mask.keep_large(m, 1000).sum() == 8


# --------------------------------------------------------------------------
# graph measures, on a hand-built graph
# --------------------------------------------------------------------------
def _edge(node1, node2, points, radius=2.0, label_hint=None):
    return dict(node1=node1, node2=node2,
                distance=float(np.linalg.norm(np.array(points[-1]) - np.array(points[0]))),
                skeletonVoxels=[dict(pos=list(map(float, p)),
                                     avgDistToSurface=radius, volume=1.0)
                                for p in points])


def _toy_case(sss_lateral=0.0):
    """A four-limb confluence built by hand, so the expected values are known."""
    spacing = np.array([1.0, 1.0, 1.0])
    shape = (60, 60, 60)
    labels = np.zeros(shape, np.uint8)
    conf = np.array([30, 30, 30])

    for x in range(5, 30):
        labels[x, 30, 30] = L_TRANS           # left transverse
    for x in range(31, 56):
        labels[x, 30, 30] = L_TRANS           # right transverse
    for z in range(31, 56):
        x = int(round(30 + sss_lateral * (z - 30)))
        labels[x, 30, z] = L_SSS              # SSS, optionally tilted
    for y in range(31, 56):
        labels[30, y, 30] = L_STRAIGHT        # straight sinus

    nodes = [dict(id=0, pos=[30.0, 30.0, 30.0]),
             dict(id=1, pos=[6.0, 30.0, 30.0]),
             dict(id=2, pos=[55.0, 30.0, 30.0]),
             dict(id=3, pos=[30.0 + sss_lateral * 25, 30.0, 55.0]),
             dict(id=4, pos=[30.0, 55.0, 30.0])]
    edges = [
        _edge(0, 1, [(x, 30.0, 30.0) for x in np.linspace(30, 6, 25)]),
        _edge(0, 2, [(x, 30.0, 30.0) for x in np.linspace(30, 55, 26)]),
        _edge(0, 3, [(30 + sss_lateral * (z - 30), 30.0, float(z))
                     for z in np.linspace(30, 55, 26)]),
        _edge(0, 4, [(30.0, float(y), 30.0) for y in np.linspace(30, 55, 26)]),
    ]
    return dict(nodes=nodes, edges=edges), labels, spacing, conf


def test_panel_recovers_a_straight_confluence():
    graph, labels, spacing, conf = _toy_case(sss_lateral=0.0)
    panel = measures.panel_from_graph(graph, labels, spacing, conf)

    assert panel["degree"] == 4
    assert panel["has_sss"] and panel["has_straight"]
    assert panel["has_trans_L"] and panel["has_trans_R"]
    # the two transverse limbs point in opposite directions
    assert panel["ang_transL_transR"] == pytest.approx(180.0, abs=5.0)
    # a vertical SSS has no lateral deviation
    assert panel["sss_lateral_dev"] == pytest.approx(0.0, abs=0.05)
    # every limb joins the same node, so the SSS-to-transverse gap is zero
    assert panel["gap_sss_trans"] == pytest.approx(0.0, abs=1e-6)
    # symmetric radii give no outflow dominance
    assert panel["dr_outflow_dominance"] == pytest.approx(0.0, abs=1e-6)


def test_lateral_deviation_tracks_a_tilted_sss():
    values = []
    for tilt in (0.0, 0.2, 0.5):
        graph, labels, spacing, conf = _toy_case(sss_lateral=tilt)
        values.append(measures.panel_from_graph(graph, labels, spacing, conf)["sss_lateral_dev"])
    assert values[0] < values[1] < values[2], values


def test_missing_limb_gives_nan_not_zero():
    graph, labels, spacing, conf = _toy_case()
    graph = dict(nodes=graph["nodes"], edges=graph["edges"][:3])  # drop the straight sinus
    panel = measures.panel_from_graph(graph, labels, spacing, conf)
    assert panel["degree"] == 3
    assert np.isnan(panel["ang_sss_straight"])
    assert np.isnan(panel["gap_sss_straight"])


# --------------------------------------------------------------------------
# statistics and folds
# --------------------------------------------------------------------------
def test_rank_biserial_signs_correctly():
    high = np.array([5.0, 6, 7, 8, 9])
    low = np.array([0.0, 1, 2, 3, 4])
    assert stats.rank_biserial(high, low) == pytest.approx(1.0)
    assert stats.rank_biserial(low, high) == pytest.approx(-1.0)


def test_icc_is_one_when_replicates_agree():
    import pandas as pd
    df = pd.DataFrame(dict(pid=["a", "a", "b", "b", "c", "c"],
                           v=[1.0, 1.0, 5.0, 5.0, 9.0, 9.0]))
    assert stats.icc1(df, "v") == pytest.approx(1.0)


def test_folds_are_stable_across_calls():
    y = np.array([0] * 80 + [1] * 20)
    a, b = models.folds(y), models.folds(y)
    assert len(a) == 25
    assert all(np.array_equal(x[0], z[0]) for x, z in zip(a, b))


def test_nadeau_bengio_is_more_conservative_than_a_plain_t_test():
    from scipy.stats import ttest_1samp
    rng = np.random.default_rng(0)
    diff = rng.normal(0.02, 0.05, 25)
    corrected = models.nadeau_bengio(diff, n_train=212, n_test=54)["p_value"]
    plain = ttest_1samp(diff, 0.0).pvalue
    assert corrected > plain


def test_effects_against_reference_is_unconditional_and_signed():
    import pandas as pd
    rng = np.random.default_rng(3)
    n = 120
    labels = rng.choice([1, 2, 3, 4, 5], n, p=[.5, .05, .3, .1, .05])
    df = pd.DataFrame({"high_in_variants": labels.astype(float) + rng.normal(0, .1, n),
                       "pure_noise": rng.normal(0, 1, n),
                       "label_gt": labels})
    out = stats.effects_against_reference(
        df, ["high_in_variants", "pure_noise"], n_boot=80)
    # one row per measure and per non-reference phenotype, nothing dropped
    assert len(out) == 2 * 4
    assert set(out.phenotype) == {"SSS_divergent", "SS_divergent",
                                  "circular", "trifurcated"}
    # a measure that rises with the code separates every phenotype upward
    rising = out[out.measure == "high_in_variants"]
    assert (rising.r > 0.9).all(), rising[["phenotype", "r"]]
    assert (rising.lo <= rising.r).all() and (rising.r <= rising.hi).all()
    # noise stays near zero and its interval covers it
    noise = out[out.measure == "pure_noise"]
    assert (noise.lo < 0).all() and (noise.hi > 0).all()


def test_effects_returns_nan_rather_than_dropping_a_small_group():
    import pandas as pd
    labels = np.array([1] * 20 + [2] * 2 + [3] * 20 + [4] * 20 + [5] * 20)
    df = pd.DataFrame({"v": np.arange(len(labels), dtype=float), "label_gt": labels})
    out = stats.effects_against_reference(df, ["v"], n_boot=40)
    tiny = out[out.phenotype == "SSS_divergent"].iloc[0]
    assert tiny.n_cmp == 2 and np.isnan(tiny.r)
    assert out.r.notna().sum() == 3
