from pathlib import Path
import sys
import threading
import time
import cv2
import numpy as np

try:
    import winsound

    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


def _load_cascade_classifier(filename: str) -> cv2.CascadeClassifier:
    """Load a Haar cascade XML from bundled project files first, then OpenCV paths."""
    project_dir = Path(__file__).resolve().parent
    candidates = [
        project_dir / filename,
        project_dir / "cascades" / filename,
    ]

    cv2_data = getattr(cv2, "data", None)
    haarcascades_dir = getattr(cv2_data, "haarcascades", None)
    if haarcascades_dir:
        candidates.append(Path(haarcascades_dir) / filename)

    candidates.extend([
        Path("/usr/share/opencv4/haarcascades") / filename,
        Path("/usr/share/opencv/haarcascades") / filename,
    ])

    for path in candidates:
        if path.is_file():
            cascade = cv2.CascadeClassifier()
            if cascade.load(str(path)) and not cascade.empty():
                return cascade

    if hasattr(cv2, "samples") and hasattr(cv2.samples, "findFile"):
        for rel in (f"haarcascades/{filename}", filename):
            try:
                resolved = cv2.samples.findFile(rel)
                if resolved and Path(resolved).is_file():
                    cascade = cv2.CascadeClassifier()
                    if cascade.load(resolved) and not cascade.empty():
                        return cascade
            except Exception:
                pass

    raise RuntimeError(
        f"Failed to load OpenCV Haar cascade '{filename}'. "
        f"Place it next to sleep_detection_alarm.py and push to GitHub."
    )


class SleepDrivingAlarmOpenCV:
    def __init__(self, camera_index: int = 0, enable_audio: bool = True):
        self.modes = {
            "driving": {
                "label": "DRIVING MODE",
                "threshold_sec": 1.5,
                "warning": "WAKE UP! SLEEP DETECTED WHILE DRIVING!",
            },
            "study": {
                "label": "STUDY MODE",
                "threshold_sec": 3.0,
                "warning": "STAY AWAKE! DROWSINESS DETECTED WHILE STUDYING!",
            },
        }
        self.current_mode = "driving"
        self.enable_audio = enable_audio

        self.camera_index = camera_index
        self.closed_duration = 0.0
        self.last_frame_time = None
        self.alarm_active = False
        self.alert_count = 0
        self.running = True
        self.alarm_thread = None

        self.face_cascade = _load_cascade_classifier("haarcascade_frontalface_default.xml")
        self.eye_cascade = _load_cascade_classifier("haarcascade_eye_tree_eyeglasses.xml")

    def _alarm_loop(self):
        """Background thread that plays pulsing waking alarm tones while active."""
        while self.alarm_active and self.running and self.enable_audio:
            if HAS_WINSOUND:
                winsound.Beep(1100, 220)
                time.sleep(0.08)
                winsound.Beep(1450, 220)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
                time.sleep(0.35)

    def start_alarm(self):
        """Activates the waking alarm if not already ringing."""
        if not self.alarm_active:
            self.alarm_active = True
            self.alert_count += 1
            if self.enable_audio:
                self.alarm_thread = threading.Thread(target=self._alarm_loop, daemon=True)
                self.alarm_thread.start()

    def stop_alarm(self):
        """Silences the waking alarm once the user opens their eyes or resets."""
        self.alarm_active = False

    def reset_alarm(self):
        """Resets closed-eye timer and silences any active alarm."""
        self.closed_duration = 0.0
        self.stop_alarm()

    def set_mode(self, mode: str):
        if mode in self.modes and mode != self.current_mode:
            self.current_mode = mode
            self.reset_alarm()

    def toggle_mode(self):
        """Switches between Driving Mode (1.5s) and Study Mode (3.0s)."""
        next_mode = "study" if self.current_mode == "driving" else "driving"
        self.set_mode(next_mode)

    def draw_hud(self, frame, face_detected: bool, eyes_open: bool):
        """Renders OpenCV vector graphics HUD overlays onto the video frame."""
        h, w, _ = frame.shape
        mode_cfg = self.modes[self.current_mode]
        threshold = mode_cfg["threshold_sec"]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 72), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

        cv2.putText(
            frame,
            f"SLEEP DETECTION ALARM | {mode_cfg['label']}",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (56, 189, 248),
            2,
        )
        cv2.putText(
            frame,
            f"Closed: {self.closed_duration:.1f}s / {threshold:.1f}s | Alerts: {self.alert_count}",
            (16, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (226, 232, 240),
            1,
        )

        progress = min(1.0, self.closed_duration / threshold)
        bar_w = int((w - 32) * progress)
        bar_color = (0, 0, 255) if self.alarm_active else (0, 191, 255)
        cv2.rectangle(frame, (16, 76), (w - 16, 86), (51, 65, 85), -1)
        if bar_w > 0:
            cv2.rectangle(frame, (16, 76), (16 + bar_w, 86), bar_color, -1)

        footer = frame.copy()
        cv2.rectangle(footer, (0, h - 54), (w, h), (15, 23, 42), -1)
        cv2.addWeighted(footer, 0.75, frame, 0.25, 0, frame)

        btn_w = 168
        btn_x1 = w - btn_w - 14
        btn_y1 = h - 44
        btn_x2 = w - 14
        btn_y2 = h - 12
        btn_color = (0, 0, 220) if self.alarm_active else (0, 128, 0)
        btn_label = "ALERT: ALARM ON" if self.alarm_active else "ALERT: ACTIVE"
        cv2.rectangle(frame, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_color, -1)
        cv2.putText(
            frame,
            btn_label,
            (btn_x1 + 12, h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )

        status_text = (
            "Eyes Open"
            if eyes_open
            else ("Eyes Closed" if face_detected else "No Face")
        )
        cv2.putText(
            frame,
            f"Status: {status_text} | [M] Mode [R] Silence [Q] Quit",
            (16, h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (248, 250, 252),
            1,
        )

        if self.alarm_active:
            cv2.rectangle(frame, (4, 4), (w - 4, h - 4), (0, 0, 255), 8)

    def process_frame(self, frame: np.ndarray, mirror: bool = True) -> np.ndarray:
        """Processes a single BGR frame for web/embedded callers without cv2.imshow."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame

        output = cv2.flip(frame, 1) if mirror else frame.copy()

        now = time.time()
        dt = 0.0 if self.last_frame_time is None else min(1.0, max(0.0, now - self.last_frame_time))
        self.last_frame_time = now

        gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(110, 110),
        )

        face_detected = len(faces) > 0
        eyes_open = False

        for (fx, fy, fw, fh) in faces:
            roi_gray = gray[fy : fy + int(fh * 0.55), fx : fx + fw]
            eyes = self.eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(24, 24),
            )

            eyes_open = len(eyes) >= 1
            indicator_color = (0, 128, 0) if eyes_open else (0, 0, 255)
            head_center = (fx + fw // 2, fy + fh // 2)
            head_axes = (int(fw * 0.45), int(fh * 0.60))
            cv2.ellipse(output, head_center, head_axes, 0, 0, 360, indicator_color, 2)

            for (ex, ey, ew, eh) in eyes:
                eye_center = (fx + ex + ew // 2, fy + ey + eh // 2)
                eye_radius = max(1, max(ew, eh) // 2)
                cv2.circle(output, eye_center, eye_radius, indicator_color, 2)
            break

        threshold = self.modes[self.current_mode]["threshold_sec"]
        if face_detected and not eyes_open:
            self.closed_duration += dt
            if self.closed_duration >= threshold:
                self.start_alarm()
        else:
            self.closed_duration = max(0.0, self.closed_duration - dt * 2.0)
            if eyes_open and self.alarm_active and self.closed_duration == 0.0:
                self.stop_alarm()

        self.draw_hud(output, face_detected, eyes_open)
        return output

    def run(self):
        """Main OpenCV real-time webcam capture and drowsiness detection loop."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam. Ensure a camera is connected.")

        print("[INFO] OpenCV Sleep Driving Alarm started.")
        print("[CONTROLS] Press 'M' to switch Driving/Study mode, 'R' to silence alarm, 'Q' to quit.")
        self.last_frame_time = time.time()

        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = self.process_frame(frame, mirror=True)
                cv2.imshow("Sleep Driving Alarm - Group 12 ", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("m"), ord("M")):
                    self.toggle_mode()
                elif key in (ord("r"), ord("R")):
                    self.reset_alarm()
        finally:
            self.running = False
            self.stop_alarm()
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    app = SleepDrivingAlarmOpenCV(camera_index=0, enable_audio=True)
    app.run()