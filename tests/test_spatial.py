import pytest
from src.spatial import SpatialEstimator


@pytest.mark.parametrize(
    "box, frame_w, frame_h, expected_position, expected_distance",
    [
        ((0, 0, 100, 100), 300, 300, "left", "medium"),
        ((100, 0, 200, 100), 300, 300, "center", "medium"),
        ((200, 0, 300, 100), 300, 300, "right", "medium"),
        ((0, 0, 300, 300), 300, 300, "center", "close"),
        ((0, 0, 200, 200), 300, 300, "center", "close"),
    ],
)
def test_spatial_estimates(box, frame_w, frame_h, expected_position, expected_distance):
    estimator = SpatialEstimator({"close": 25, "medium": 8})
    result = estimator.describe("person", box, frame_w, frame_h)
    assert result["position"] == expected_position
    assert result["distance"] == expected_distance


def test_describe_phrase():
    estimator = SpatialEstimator({"close": 25, "medium": 8})
    result = estimator.describe("chair", (150, 0, 250, 150), 300, 300)
    assert "chair" in result["phrase"]
    assert "ahead" in result["phrase"] or "to your right" in result["phrase"]
