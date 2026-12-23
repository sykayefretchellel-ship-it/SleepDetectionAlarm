import threading
import av
import numpy as np
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from sleep_detection_alarm import SleepDrivingAlarmOpenCV

st.set_page_config(page_title="Sleep Driving Alarm", layout="centered")
st.title("Sleep Driving Alarm (Live Web Demo)")

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


class AlarmVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.detector = SleepDrivingAlarmOpenCV(enable_audio=False)
        self.target_mode = "driving"

    def set_mode(self, new_mode: str) -> None:
        with self._lock:
            self.target_mode = new_mode

    def reset_alarm(self) -> None:
        with self._lock:
            self.detector.reset_alarm()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        if img is None or not isinstance(img, np.ndarray) or img.size == 0:
            return frame

        with self._lock:
            self.detector.set_mode(self.target_mode)
            processed = self.detector.process_frame(img, mirror=True)

        if processed is None or not isinstance(processed, np.ndarray) or processed.size == 0:
            return frame

        return av.VideoFrame.from_ndarray(processed, format="bgr24")


col_mode, col_reset = st.columns([3, 1])
with col_mode:
    mode = st.selectbox("Mode", ["driving", "study"], key="alarm_mode")
with col_reset:
    st.write("")
    reset_clicked = st.button("Reset Alarm", use_container_width=True)

ctx = webrtc_streamer(
    key="sleep-alarm",
    video_processor_factory=AlarmVideoProcessor,
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False},
)

if ctx.video_processor is not None:
    ctx.video_processor.set_mode(mode)
    if reset_clicked:
        ctx.video_processor.reset_alarm()