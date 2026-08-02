import argparse
import time
import signal
import sys
import yaml
import cv2
from src.camera import WebcamCamera, CameraError
from src.detector import Detector
from src.spatial import SpatialEstimator
from src.audio_alerts import AudioAlerts
from src.overlay import OverlayRenderer


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def parse_args():
    parser = argparse.ArgumentParser(description="Assistive Vision object detection")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--headless", action="store_true", help="Run without a GUI window")
    group.add_argument("--gui", action="store_true", help="Force a visible GUI overlay window")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--preferred-target", choices=["cpu", "opencl"], default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    camera_cfg = config.get("camera", {})
    camera_index = args.camera if args.camera is not None else camera_cfg.get("index", 0)
    width = camera_cfg.get("width", 640)
    height = camera_cfg.get("height", 480)
    preferred_target = args.preferred_target or config["detection"].get("preferred_target", "cpu")
    audio_enabled = not args.no_audio and config.get("audio", {}).get("enabled", True)
    confidence_threshold = args.confidence if args.confidence is not None else config["detection"]["confidence_threshold"]

    try:
        camera = WebcamCamera(camera_index, width, height)
    except CameraError as exc:
        print(exc)
        sys.exit(1)

    detector = Detector(config_path=args.config, preferred_target=preferred_target)
    spatial = SpatialEstimator(config.get("spatial", {}).get("distance_thresholds"))
    audio = AudioAlerts(
        cooldown_seconds=config.get("audio", {}).get("cooldown_seconds", 4),
        speech_rate=config.get("audio", {}).get("speech_rate", 175),
        enabled=audio_enabled,
        backend=config.get("audio", {}).get("backend"),
    )

    if audio_enabled:
        if audio.backend:
            print(f"Audio backend: {audio.backend}")
            audio.speak("Audio system initialized")
        else:
            print("Audio system disabled: no usable backend found")
    overlay = OverlayRenderer()
    transcript_history = []
    last_annotated = []

    running = True

    def handle_signal(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    last_time = time.time()
    fps = 0.0
    last_detection_time = 0.0
    detection_interval = config["detection"].get("interval_seconds", 0)

    show_gui = not args.headless or args.gui
    try:
        while running:
            frame = camera.read()
            if frame is None:
                time.sleep(0.01)
                continue

            now = time.time()
            if detection_interval <= 0 or now - last_detection_time >= detection_interval:
                detections = detector.detect(frame, confidence_threshold=confidence_threshold)
                last_detection_time = now
                annotated = []
                for detection in detections:
                    desc = spatial.describe(detection["label"], detection["box"], width, height)
                    detection.update(desc)
                    annotated.append(detection)
                last_annotated = annotated
                announced = audio.queue_alerts(annotated)
                if announced:
                    transcript_history.extend(announced)
                    transcript_history = transcript_history[-20:]
                    audio.queue_transcript(transcript_history)
            else:
                annotated = last_annotated

            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, now - last_time)) if fps else 1.0 / max(1e-6, now - last_time)
            last_time = now

            if show_gui:
                display_frame = overlay.draw(frame.copy(), annotated, fps=fps, transcript_lines=transcript_history)
                cv2.imshow("Assistive Vision", display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    running = False
    finally:
        camera.stop()
        audio.stop()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
