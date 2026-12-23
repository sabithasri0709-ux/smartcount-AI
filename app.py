
import streamlit as st
import cv2
import requests
import base64
import time
import numpy as np

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
)


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="SmartCount AI",
    page_icon="📦",
    layout="wide"
)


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
# SECURE API KEY
# -----------------------------

try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()

except Exception:
    API_KEY = ""


# -----------------------------
# ROBOFLOW DETECTION FUNCTION
# -----------------------------

def detect_bottles(image, api_key):

    success, buffer = cv2.imencode(".jpg", image)

    if not success:
        raise ValueError("Could not encode image.")

    image_base64 = base64.b64encode(
        buffer.tobytes()
    ).decode("utf-8")

    payload = {
        "api_key": api_key,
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
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    predictions = (
        result["outputs"][0]
        ["predictions"]["predictions"]
    )

    return predictions


# -----------------------------
# DRAW DETECTIONS
# -----------------------------

def draw_detections(image, predictions):

    image = image.copy()

    image_height, image_width = image.shape[:2]

    total = 0

    for item in predictions:

        confidence = item.get("confidence", 0)

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        x = item["x"]
        y = item["y"]
        w = item["width"]
        h = item["height"]

        x1 = max(0, int(x - w / 2))
        y1 = max(0, int(y - h / 2))

        x2 = min(image_width - 1, int(x + w / 2))
        y2 = min(image_height - 1, int(y + h / 2))

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"Full bottle {confidence:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        total += 1

    cv2.putText(
        image,
        f"Total Bottles: {total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    return image, total


# -----------------------------
# LIVE CAMERA PROCESSOR
# -----------------------------

class SmartCountProcessor(VideoProcessorBase):

    def __init__(self, key):

        self.api_key = key
        self.last_inference = 0
        self.predictions = []
        self.status = "Waiting for detection..."

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        current_time = time.monotonic()

        if current_time - self.last_inference >= 1:

            self.last_inference = current_time

            try:

                self.predictions = detect_bottles(
                    image,
                    self.api_key
                )

                self.status = "SmartCount AI: Detection active"

            except Exception as error:

                self.predictions = []

                self.status = (
                    f"API ERROR: {str(error)[:60]}"
                )

                print("Detection error:", error)

        image, total = draw_detections(
            image,
            self.predictions
        )

        cv2.putText(
            image,
            self.status[:75],
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        return frame.from_ndarray(
            image,
            format="bgr24"
        )


# -----------------------------
# APPLICATION TITLE
# -----------------------------

st.title("📦 SmartCount AI")

st.write(
    "Real-time AI product detection and counting"
)


# -----------------------------
# CHECK API KEY
# -----------------------------

if not API_KEY:

    st.error(
        "Roboflow API key is missing. "
        "Please configure ROBOFLOW_API_KEY "
        "in Streamlit Cloud Secrets."
    )

    st.stop()


# -----------------------------
# INPUT SELECTION
# -----------------------------

input_mode = st.radio(
    "Choose detection method",
    ["Live Camera", "Upload Photo"],
    horizontal=True
)


# -----------------------------
# LIVE CAMERA
# -----------------------------

if input_mode == "Live Camera":

    camera_choice = st.radio(
        "Select Camera",
        ["Back Camera", "Front Camera"],
        horizontal=True
    )

    if camera_choice == "Back Camera":
        facing_mode = "environment"
    else:
        facing_mode = "user"

    st.info(
        "Allow camera permission when your browser asks. "
        "Point the camera at your bottles for automatic detection."
    )

    webrtc_streamer(
        key=f"smartcount-{camera_choice}",

        video_processor_factory=lambda: SmartCountProcessor(
            API_KEY
        ),

        media_stream_constraints={
            "video": {
                "facingMode": facing_mode
            },
            "audio": False
        },

        rtc_configuration={
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        },

        async_processing=True
    )


# -----------------------------
# UPLOAD PHOTO
# -----------------------------

elif input_mode == "Upload Photo":

    uploaded_file = st.file_uploader(
        "Choose a bottle image from your gallery",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.frombuffer(
            uploaded_file.getvalue(),
            np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Unable to read this image.")

        else:

            st.image(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Uploaded Image",
                use_container_width=True
            )

            if st.button(
                "Detect and Count Bottles",
                type="primary"
            ):

                with st.spinner(
                    "SmartCount AI is detecting bottles..."
                ):

                    try:

                        predictions = detect_bottles(
                            image,
                            API_KEY
                        )

                        result_image, total = draw_detections(
                            image,
                            predictions
                        )

                        st.success(
                            f"Total Bottles Detected: {total}"
                        )

                        st.image(
                            cv2.cvtColor(
                                result_image,
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="Detection Result",
                            use_container_width=True
                        )

                    except Exception as error:

                        st.error(
                            f"Detection failed: {error}"
                        )
