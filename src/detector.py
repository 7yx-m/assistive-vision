import os
import cv2
import yaml

CLASS_NAMES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

class Detector:
    def __init__(self, config_path="config.yaml", preferred_target="cpu"):
        self.config = self._load_config(config_path)
        self.net = self._load_model(
            self.config["detection"]["model_prototxt"],
            self.config["detection"]["model_weights"],
            preferred_target,
        )
        self.target_classes = self.config["detection"].get("target_classes", [])

    def _load_config(self, config_path):
        with open(config_path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def _load_model(self, prototxt, model_path, preferred_target):
        if not os.path.isfile(prototxt) or not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model files not found. Expected: {prototxt}, {model_path}"
            )
        # OpenCV 5+ provides readNet and may not expose readNetFromCaffe.
        if hasattr(cv2.dnn, "readNetFromCaffe"):
            net = cv2.dnn.readNetFromCaffe(prototxt, model_path)
        else:
            net = cv2.dnn.readNet(prototxt, model_path)
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
            if preferred_target == "opencl":
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
            else:
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception:
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return net

    def detect(self, frame, confidence_threshold=None):
        if confidence_threshold is None:
            confidence_threshold = self.config["detection"]["confidence_threshold"]
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            0.007843,
            (300, 300),
            127.5,
            swapRB=False,
            crop=False,
        )
        self.net.setInput(blob)
        detections = self.net.forward()
        results = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < confidence_threshold:
                continue
            class_idx = int(detections[0, 0, i, 1])
            label = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else "unknown"
            if self.target_classes and label not in self.target_classes:
                continue
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            results.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "box": (x1, y1, x2, y2),
                }
            )
        return results
