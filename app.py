import av
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from sleep_detection_alarm import SleepDrivingAlarmOpenCV

st.set_page_config(page_title="Sleep Driving Alarm", layout="centered")
st.title("Sleep Driving Alarm (Live Web Demo)")

mode = st.selectbox("Mode", ["driving", "study"])

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


class AlarmVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.detector = SleepDrivingAlarmOpenCV()
        if hasattr(self.detector, "current_mode"):
            self.detector.current_mode = mode

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        if hasattr(self.detector, "current_mode"):
            self.detector.current_mode = mode

        if hasattr(self.detector, "process_frame"):
            processed = self.detector.process_frame(img)
            if processed is not None:
                img = processed
        elif hasattr(self.detector, "draw_hud"):
            drawn = self.detector.draw_hud(img, True)
            if drawn is not None:
                img = drawn

        return av.VideoFrame.from_ndarray(img, format="bgr24")


webrtc_streamer(
    key="sleep-alarm",
    video_processor_factory=AlarmVideoProcessor,
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False},
)