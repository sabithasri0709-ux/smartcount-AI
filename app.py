
import streamlit as st
import cv2
import requests
import base64
import time
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# -----------------------------
# SMARTCOUNT AI CONFIGURATION
# -----------------------------

WORKSPACE = "inventory-5wcwr"

WORKFLOW_ID = (
    "product-detector-nerm5-rfdetr-small-t1-"
    "vproduct-detector-nerm5-5-rfdetr-small-t1-logic"
)

API_URL = (
    f"https://serverless.roboflow.com/"
    f"{WORKSPACE}/workflows/{WORKFLOW_ID}"
)

CONFIDENCE_THRESHOLD = 0.50


# -----------------------------
# PAGE DESIGN
# -----------------------------

st.set_page_config(
    page_title="SmartCount AI",
    page_icon="📦",
    layout="wide"
)

st.title("📦 SmartCount AI")
st.write("Real-time AI product detection and counting")

api_key = st.sidebar.text_input(
    "Roboflow API Key",
    type="password",
    help="Enter your private Roboflow API key."
)

st.info("Enter your Roboflow API key in the sidebar, then start the camera.")


# -----------------------------
# LIVE CAMERA DETECTION
# -----------------------------

class SmartCountProcessor(VideoProcessorBase):

    def __init__(self, key):
        self.api_key = key
        self.last_inference = 0
        self.predictions = []

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        current_time = time.monotonic()

        # Send a frame to Roboflow once per second
        if current_time - self.last_inference >= 1:

            self.last_inference = current_time

            try:
                _, buffer = cv2.imencode(".jpg", image)

                image_base64 = base64.b64encode(
                    buffer
                ).decode("utf-8")

                payload = {
                    "api_key": self.api_key,
                    "inputs": {
                        "image": {
                            "type": "base64",
                            "value": image_base64
                        }
                    }
                }

                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=30
                )

                response.raise_for_status()

                result = response.json()

                self.predictions = (
                    result["outputs"][0]
                    ["predictions"]["predictions"]
                )

            except Exception as error:
                print("Detection error:", error)

        total = 0

        for prediction in self.predictions:

            confidence = prediction.get("confidence", 0)

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            total += 1

            x = int(prediction["x"])
            y = int(prediction["y"])
            w = int(prediction["width"])
            h = int(prediction["height"])

            x1 = int(x - w / 2)
            y1 = int(y - h / 2)
            x2 = int(x + w / 2)
            y2 = int(y + h / 2)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"Full bottle {confidence:.2f}"

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.putText(
            image,
            f"Total Products: {total}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        return frame.from_ndarray(image, format="bgr24")


# -----------------------------
# START CAMERA
# -----------------------------

if api_key:

    webrtc_streamer(
        key="smartcount-camera",
        video_processor_factory=lambda: SmartCountProcessor(api_key),
        media_stream_constraints={
            "video": {
                "facingMode": "environment"
            },
            "audio": False
        },
        async_processing=True
    )

else:
    st.warning("Please enter your Roboflow API key to start detection.")
