# Assistive Vision

Real-time object detection and spatial awareness for visually impaired users.

## Overview

This project captures webcam frames, detects objects with MobileNet SSD, estimates relative position and rough distance, and speaks natural-language alerts using offline TTS.

## Setup

```bash
cd assistive-vision
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
bash models/download_models.sh
```

If you do not have Bash on Windows, use Git Bash, WSL, or download the model files manually and place them in `models/`.

## Run

```bash
python main.py
python main.py --gui
python main.py --headless
python main.py --confidence 0.6 --no-audio
```

Use `--gui` to force a visible overlay window for debugging and confirmation. Use `--headless` for audio-only operation.

## Config

Edit `config.yaml` to adjust camera resolution, confidence threshold, detection interval, target classes, spatial thresholds, or audio settings.

The `detection.interval_seconds` setting controls how often detection runs. Set `10` to detect once every 10 seconds.

## Limitations

- Distance estimation uses bounding box area, not true depth.
- MobileNet SSD recognizes 20 Pascal VOC classes only.
- Offline TTS is reliable but robotic compared to cloud voices.

## Future upgrades

- Replace MobileNet SSD with YOLOv8n or other ONNX model.
- Add monocular depth estimation with MiDaS.
- Add haptic feedback support.
- Build a mobile frontend for Android/iOS.
