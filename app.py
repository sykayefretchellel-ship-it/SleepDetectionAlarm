import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from sleep_detection_alarm import SleepDrivingAlarmOpenCV

st.set_page_config(page_title="Sleep Driving Alarm", layout="centered")
st.title("Sleep Driving Alarm (Live Web Demo)")

mode = st.selectbox("Mode", ["driving", "study"])


class AlarmVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.detector = SleepDrivingAlarmOpenCV()
        if hasattr(self.detector, "current_mode"):
            self.detector.current_mode = mode

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        if hasattr(self.detector, "current_mode"):
            self.detector.current_mode = mode

        # Match this call to the frame method in SleepDrivingAlarmOpenCV
        # (avoid calling cv2.VideoCapture or cv2.imshow inside recv)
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
    media_stream_constraints={"video": True, "audio": False},
)