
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
    "product-detector-nerm5-5-rfdetr-small-t1-"
    "vproduct-detector-nerm5-5-rfdetr-small-t1-logic"
)

API_URL = (
    f"https://serverless.roboflow.com/"
    f"{WORKSPACE}/workflows/{WORKFLOW_ID}"
)

CONFIDENCE_THRESHOLD = 0.50


# -----------------------------
# EXTRACT PREDICTIONS
# -----------------------------

def extract_predictions(data):

    if isinstance(data, dict):

        predictions = data.get("predictions")

        if isinstance(predictions, list):
            return predictions

        if isinstance(predictions, dict):
            found = extract_predictions(predictions)
            if found is not None:
                return found

        for value in data.values():
            found = extract_predictions(value)

            if found is not None:
                return found

    elif isinstance(data, list):

        for item in data:
            found = extract_predictions(item)

            if found is not None:
                return found

    return None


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

st.info(
    "Enter your Roboflow API key in the sidebar, "
    "then start the camera."
)


# -----------------------------
# LIVE CAMERA DETECTION
# -----------------------------

class SmartCountProcessor(VideoProcessorBase):

    def __init__(self, key):

        self.api_key = key
        self.last_inference = 0
        self.predictions = []
        self.status = "Waiting for camera..."
        self.status_color = (0, 255, 255)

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
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    timeout=30
                )

                response.raise_for_status()

                result = response.json()

                predictions = extract_predictions(result)

                if predictions is None:

                    self.predictions = []
                    self.status = (
                        "API OK - Prediction field not found"
                    )
                    self.status_color = (0, 165, 255)

                    print(
                        "Roboflow response structure:",
                        str(result)[:1500]
                    )

                else:

                    self.predictions = predictions

                    self.status = (
                        f"API OK - {len(predictions)} "
                        "raw predictions"
                    )

                    self.status_color = (0, 255, 0)

                    print(
                        "Roboflow predictions:",
                        len(predictions)
                    )

            except Exception as error:

                self.predictions = []

                self.status = (
                    f"API ERROR: {str(error)[:65]}"
                )

                self.status_color = (0, 0, 255)

                print("Detection error:", error)

        # -----------------------------
        # DRAW DETECTION BOXES
        # -----------------------------

        total = 0

        for prediction in self.predictions:

            if not isinstance(prediction, dict):
                continue

            confidence = prediction.get("confidence", 0)

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            required_values = [
                "x", "y", "width", "height"
            ]

            if not all(
                key in prediction
                for key in required_values
            ):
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

        # -----------------------------
        # DISPLAY STATUS AND COUNT
        # -----------------------------

        cv2.putText(
            image,
            self.status[:75],
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            self.status_color,
            2
        )

        cv2.putText(
            image,
            f"Total Products: {total}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        return frame.from_ndarray(
            image,
            format="bgr24"
        )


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

    st.warning(
        "Please enter your Roboflow API key "
        "to start detection."
    )
