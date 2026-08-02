import os
import cv2
import numpy as np
import pytest
from src.detector import Detector


@pytest.fixture(scope="module")
def detector():
    cwd = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(cwd, ".."))
    config_path = os.path.join(project_root, "config.yaml")
    return Detector(config_path=config_path)


def test_detector_initializes(detector):
    assert detector.net is not None


def test_detector_on_blank_image(detector):
    blank = 255 * np.ones((480, 640, 3), dtype="uint8")
    results = detector.detect(blank, confidence_threshold=0.5)
    assert isinstance(results, list)
