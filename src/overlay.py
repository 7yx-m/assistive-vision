import cv2

class OverlayRenderer:
    def __init__(self, max_transcript_lines=6):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.max_transcript_lines = max_transcript_lines

    def _draw_transcript(self, frame, transcript_lines):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        text_color = (255, 255, 255)
        bg_color = (0, 0, 0)
        alpha = 0.6
        line_height = 20
        box_height = line_height * (len(transcript_lines) + 1) + 10
        cv2.rectangle(overlay, (0, h - box_height), (w, h), bg_color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        y = h - box_height + 25
        cv2.putText(frame, "Transcript:", (10, y - 10), self.font, 0.6, text_color, 2)
        for line in transcript_lines[-self.max_transcript_lines :]:
            cv2.putText(frame, line, (10, y), self.font, 0.5, text_color, 1)
            y += line_height

    def draw(self, frame, detections, fps=None, transcript_lines=None):
        for detection in detections:
            x1, y1, x2, y2 = detection["box"]
            label = detection.get("label", "object")
            confidence = detection.get("confidence", 0.0)
            text = f"{label}: {confidence:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1, max(y1 - 10, 15)), self.font, 0.5, (255, 255, 255), 1)
        if fps is not None:
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), self.font, 0.7, (0, 255, 255), 2)
        if transcript_lines:
            self._draw_transcript(frame, transcript_lines)
        return frame
