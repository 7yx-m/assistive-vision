from typing import Tuple

POSITION_LABELS = {
    "left": "to your left",
    "center": "ahead",
    "right": "to your right",
}

DISTANCE_BUCKETS = [
    ("close", 25),
    ("medium", 8),
]

class SpatialEstimator:
    def __init__(self, distance_thresholds=None):
        if distance_thresholds is None:
            distance_thresholds = {"close": 25, "medium": 8}
        self.distance_thresholds = distance_thresholds

    def get_position(self, box, frame_width):
        x1, _, x2, _ = box
        center_x = (x1 + x2) / 2.0
        third = frame_width / 3.0
        if center_x < third:
            return "left"
        elif center_x < third * 2:
            return "center"
        return "right"

    def get_distance_bucket(self, box, frame_width, frame_height):
        x1, y1, x2, y2 = box
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        frame_area = frame_width * frame_height
        if frame_area <= 0:
            return "far"
        pct = (box_area / frame_area) * 100.0
        if pct >= self.distance_thresholds.get("close", 25):
            return "close"
        if pct >= self.distance_thresholds.get("medium", 8):
            return "medium"
        return "far"

    def describe(self, label, box, frame_width, frame_height):
        position = self.get_position(box, frame_width)
        distance = self.get_distance_bucket(box, frame_width, frame_height)
        phrase = f"{label}, {POSITION_LABELS[position]}, {distance}"
        return {
            "label": label,
            "position": position,
            "distance": distance,
            "phrase": phrase,
        }
