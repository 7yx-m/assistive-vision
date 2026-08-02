import time
import cv2
import yaml
from src.camera import WebcamCamera
from src.detector import Detector
from src.spatial import SpatialEstimator


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main():
    config = load_config()
    camera_cfg = config.get("camera", {})
    camera = WebcamCamera(
        index=camera_cfg.get("index", 0),
        width=camera_cfg.get("width", 640),
        height=camera_cfg.get("height", 480),
    )
    detector = Detector()
    spatial = SpatialEstimator(config.get("spatial", {}).get("distance_thresholds"))

    frame_count = 0
    start = time.time()
    while frame_count < 500:
        frame = camera.read()
        if frame is None:
            continue
        detections = detector.detect(frame)
        for detection in detections:
            spatial.describe(detection["label"], detection["box"], frame.shape[1], frame.shape[0])
        frame_count += 1
    elapsed = time.time() - start
    camera.stop()
    print(f"Processed {frame_count} frames in {elapsed:.2f}s, average FPS: {frame_count/elapsed:.2f}")


if __name__ == "__main__":
    main()
