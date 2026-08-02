import os
import sys
import tempfile
import threading
import queue
import time

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

try:
    from playsound import playsound
except ImportError:
    playsound = None


class AudioAlerts:
    def __init__(self, cooldown_seconds=4, speech_rate=175, enabled=True, backend=None):
        self.backend = backend
        self.cooldown_seconds = cooldown_seconds
        self.speech_rate = speech_rate
        selected_backend = self._choose_backend()
        self.backend = selected_backend
        self.enabled = enabled and self.backend is not None
        if enabled and self.backend is None:
            print("Warning: no audio backend available. Install pyttsx3 or gTTS+playsound.")
        self.alert_queue = queue.Queue()
        self.history = {}
        self.tracks = []
        self.last_transcript_index = 0
        self.lock = threading.Lock()
        self.engine_lock = threading.Lock()
        self.stopped = threading.Event()
        self.engine = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _choose_backend(self):
        if self.backend is not None:
            if self.backend == "google" and gTTS is not None and playsound is not None:
                return "google"
            if self.backend == "pyttsx3" and pyttsx3 is not None:
                return "pyttsx3"
            return None
        if pyttsx3 is not None:
            return "pyttsx3"
        if gTTS is not None and playsound is not None:
            return "google"
        return None

    def _create_engine(self):
        if self.backend != "pyttsx3":
            return None
        try:
            driver = "sapi5" if sys.platform.startswith("win") else None
            engine = pyttsx3.init(driverName=driver) if driver else pyttsx3.init()
            engine.setProperty("rate", self.speech_rate)
            engine.setProperty("volume", 0.9)
            return engine
        except Exception as exc:
            print(f"Audio init failed: {exc}")
            return None

    def _should_announce(self, phrase):
        now = time.time()
        last_time = self.history.get(phrase)
        if last_time is None or now - last_time >= self.cooldown_seconds:
            self.history[phrase] = now
            return True
        return False

    def _center(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _distance(self, box1, box2):
        cx1, cy1 = self._center(box1)
        cx2, cy2 = self._center(box2)
        return abs(cx1 - cx2) + abs(cy1 - cy2)

    def _has_significant_motion(self, detection, track):
        if track is None or track.get("box") is None:
            return True
        last_box = track["box"]
        center_delta = self._distance(detection["box"], last_box)
        x1, y1, x2, y2 = detection["box"]
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        last_area = max(0, last_box[2] - last_box[0]) * max(0, last_box[3] - last_box[1])
        if last_area <= 0:
            return True
        area_change = abs(box_area - last_area) / last_area
        return center_delta >= 1 or area_change >= 0.02

    def _motion_text(self, detection, track):
        if track is None or track.get("box") is None:
            return ""
        x1, y1, x2, y2 = detection["box"]
        last_box = track["box"]
        center_x, center_y = self._center(detection["box"])
        last_x, last_y = self._center(last_box)
        dx = center_x - last_x
        dy = center_y - last_y
        text_parts = []
        if abs(dx) >= 1:
            text_parts.append("moving right" if dx > 0 else "moving left")
        if abs(dy) >= 1:
            text_parts.append("moving down" if dy > 0 else "moving up")
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        last_area = max(0, last_box[2] - last_box[0]) * max(0, last_box[3] - last_box[1])
        if last_area > 0:
            area_change = (box_area - last_area) / last_area
            if area_change >= 0.02:
                text_parts.append("getting closer")
            elif area_change <= -0.02:
                text_parts.append("moving away")
        return ", ".join(text_parts)

    def _find_track(self, detection, available_indices):
        best_index = None
        best_distance = float("inf")
        for idx in available_indices:
            track = self.tracks[idx]
            if track["label"] != detection["label"]:
                continue
            d = self._distance(track["box"], detection["box"])
            if d < best_distance and d < 80:
                best_distance = d
                best_index = idx
        return best_index

    def queue_alerts(self, detections):
        if not self.enabled:
            return []

        ordered = sorted(
            detections,
            key=lambda item: {"close": 0, "medium": 1, "far": 2}.get(item.get("distance"), 3),
        )
        now = time.time()
        announced = []

        with self.lock:
            used_indices = set()
            new_tracks = []
            for detection in ordered:
                match_index = self._find_track(detection, set(range(len(self.tracks))) - used_indices)
                text = detection["phrase"]
                if match_index is None:
                    text = f"{detection['label']} entered frame, {detection['phrase'].replace(detection['label'] + ', ', '')}"
                    track = {
                        "label": detection["label"],
                        "phrase": detection["phrase"],
                        "box": detection["box"],
                        "last_seen": now,
                    }
                else:
                    track = self.tracks[match_index]
                    used_indices.add(match_index)
                    motion_text = self._motion_text(detection, track)
                    if track["phrase"] != detection["phrase"]:
                        text = detection["phrase"]
                    elif self._has_significant_motion(detection, track):
                        text = detection["phrase"]
                        if motion_text:
                            text = f"{text}, {motion_text}"
                    elif not self._should_announce(detection["phrase"]):
                        text = None
                    track.update({
                        "phrase": detection["phrase"],
                        "box": detection["box"],
                        "last_seen": now,
                    })

                if text:
                    announced.append(text)
                new_tracks.append(track)

            exited_indices = [idx for idx in range(len(self.tracks)) if idx not in used_indices]
            for idx in exited_indices:
                announced.append(f"{self.tracks[idx]['label']} left frame")

            self.tracks = new_tracks

        return announced

    def speak(self, phrase):
        if not phrase:
            return
        self.alert_queue.put(phrase)

    def speak_many(self, phrases):
        for phrase in phrases:
            self.speak(phrase)

    def queue_transcript(self, transcript_lines):
        with self.lock:
            if self.last_transcript_index > len(transcript_lines):
                self.last_transcript_index = len(transcript_lines)
            for line in transcript_lines[self.last_transcript_index :]:
                self.alert_queue.put(line)
                self.last_transcript_index += 1

    def _run(self):
        self.engine = self._create_engine()
        while not self.stopped.is_set():
            try:
                phrase = self.alert_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if self.backend == "google" and gTTS is not None and playsound is not None:
                    self._speak_with_google(phrase)
                elif self.engine is not None and self.backend == "pyttsx3":
                    with self.engine_lock:
                        self.engine.say(phrase)
                        self.engine.runAndWait()
                else:
                    print(f"Audio alert: {phrase}")
            except Exception as exc:
                print(f"AudioAlerts error: {exc}")
            finally:
                self.alert_queue.task_done()

    def _speak_with_google(self, phrase):
        try:
            tts = gTTS(text=phrase, lang="en")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fh:
                temp_file = fh.name
            tts.save(temp_file)
            playsound(temp_file)
        finally:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except Exception:
                pass

    def stop(self):
        self.stopped.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        if self.engine is not None:
            try:
                self.engine.stop()
            except Exception:
                pass
