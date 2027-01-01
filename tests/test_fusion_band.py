"""Inconclusive-band lower edge 0.25 (2027-01-01, FF++ dev + LOFO-OOF
selection; see src/opendeepfake/fusion.py). Scores in [0.25, 0.60] must
read INCONCLUSIVE, never LIKELY_AUTHENTIC."""
from opendeepfake.fusion import fuse


def _assess(score):
    return fuse({"image": {"available": True, "score": score,
                           "confidence": 0.9}})["assessment"]


def test_band_lower_edge_025():
    assert _assess(0.24) == "LIKELY_AUTHENTIC"
    assert _assess(0.25) == "INCONCLUSIVE"
    assert _assess(0.30) == "INCONCLUSIVE"  # authentic under old 0.35 edge
    assert _assess(0.60) == "INCONCLUSIVE"
    assert _assess(0.90) == "POTENTIALLY_MANIPULATED"
