
import streamlit as st
import streamlit.components.v1 as components
import cv2
import requests
import base64
import time
import av
import threading
import numpy as np

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SmartCount AI",
    page_icon="📦",
    layout="wide"
)

st.title("📦 SmartCount AI")
st.caption("AI-powered full bottle and container counting")


# ==================================================
# 2. ROBOFLOW CONFIGURATION
# ==================================================

WORKSPACE = "inventory-5wcwr"

WORKFLOW_ID = (
    "product-detector-nerm5-5-rfdetr-small-t1-"
    "vproduct-detector-nerm5-5-rfdetr-small-t1-logic"
)

API_URL = (
    f"https://serverless.roboflow.com/"
    f"{WORKSPACE}/workflows/{WORKFLOW_ID}"
)

# Starting point from our earlier successful tests.
CONFIDENCE_THRESHOLD = 0.25

# Live inference interval
LIVE_INTERVAL = 2.0


try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()

except Exception:
    st.error(
        "ROBOFLOW_API_KEY is missing from Streamlit Secrets."
    )
    st.stop()


# ==================================================
# 3. IMAGE ENCODING
# ==================================================

def encode_image(image):

    success, buffer = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )

    if not success:
        raise ValueError("Unable to encode image.")

    return base64.b64encode(
        buffer
    ).decode("utf-8")


# ==================================================
# 4. ROBOFLOW DETECTION
# ==================================================

def detect_bottles(image):

    image_base64 = encode_image(image)

    payload = {
        "api_key": API_KEY,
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
        timeout=(10, 60)
    )

    response.raise_for_status()

    result = response.json()

    try:
        predictions = (
            result["outputs"][0]
            ["predictions"]["predictions"]
        )

    except (KeyError, IndexError, TypeError):
        raise ValueError(
            "Unexpected Roboflow response format."
        )

    height, width = image.shape[:2]

    final_predictions = []

    # Use the model's predictions directly.
    # No additional NMS or tile merging.

    for prediction in predictions:

        confidence = float(
            prediction.get("confidence", 0)
        )

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        center_x = float(prediction["x"])
        center_y = float(prediction["y"])

        box_width = float(prediction["width"])
        box_height = float(prediction["height"])

        x1 = int(center_x - box_width / 2)
        y1 = int(center_y - box_height / 2)

        x2 = int(center_x + box_width / 2)
        y2 = int(center_y + box_height / 2)

        # Keep boxes inside the image.

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))

        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        final_predictions.append({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "confidence": confidence
        })

    return final_predictions


# ==================================================
# 5. DRAW BOUNDING BOXES
# ==================================================

def draw_detections(image, predictions):

    output = image.copy()

    for prediction in predictions:

        x1 = prediction["x1"]
        y1 = prediction["y1"]

        x2 = prediction["x2"]
        y2 = prediction["y2"]

        confidence = prediction["confidence"]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 220, 100),
            1
        )

        cv2.putText(
            output,
            f"{confidence:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 220, 100),
            1
        )

    total = len(predictions)

    cv2.rectangle(
        output,
        (10, 10),
        (270, 58),
        (20, 35, 25),
        -1
    )

    cv2.putText(
        output,
        f"Total Bottles: {total}",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2
    )

    return output


# ==================================================
# 6. LIVE CAMERA PROCESSOR
# ==================================================

class SmartCountProcessor(VideoProcessorBase):

    def __init__(self):

        self.lock = threading.Lock()

        self.latest_frame = None

        self.predictions = []

        self.status = "Waiting for camera"

        self.error_message = ""

        self.last_inference_time = 0

        self.running = True

        # Run Roboflow requests separately from video frames.
        self.worker = threading.Thread(
            target=self.inference_worker,
            daemon=True
        )

        self.worker.start()

    def inference_worker(self):

        while self.running:

            current_time = time.time()

            if (
                current_time - self.last_inference_time
                >= LIVE_INTERVAL
            ):

                with self.lock:

                    if self.latest_frame is None:
                        frame_to_process = None
                    else:
                        frame_to_process = (
                            self.latest_frame.copy()
                        )

                if frame_to_process is not None:

                    self.last_inference_time = current_time

                    try:

                        new_predictions = detect_bottles(
                            frame_to_process
                        )

                        with self.lock:

                            self.predictions = new_predictions

                            self.status = "Detection active"

                            self.error_message = ""

                    except Exception as error:

                        with self.lock:

                            self.status = "Detection error"

                            self.error_message = str(error)

            time.sleep(0.1)

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        with self.lock:

            self.latest_frame = image.copy()

            predictions = list(
                self.predictions
            )

            status = self.status

            error_message = self.error_message

        output = draw_detections(
            image,
            predictions
        )

        # Show camera and inference status.

        cv2.putText(
            output,
            status,
            (15, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2
        )

        if error_message:

            short_error = error_message[:90]

            cv2.putText(
                output,
                short_error,
                (15, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1
            )

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )

    def on_ended(self):

        self.running = False


# ==================================================
# 7. TABS
# ==================================================

upload_tab, camera_tab = st.tabs([
    "📁 Upload Image",
    "📷 Live Camera"
])


# ==================================================
# 8. IMAGE UPLOAD
# ==================================================

with upload_tab:

    st.subheader("Upload Inventory Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="inventory_upload"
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
                caption="Original Image",
                use_container_width=True
            )

            if st.button(
                "🔍 Count Bottles",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "SmartCount AI is detecting bottles..."
                ):

                    try:

                        predictions = detect_bottles(
                            image
                        )

                        result_image = draw_detections(
                            image,
                            predictions
                        )

                        total = len(predictions)

                        st.success(
                            "Detection completed!"
                        )

                        st.metric(
                            "Total Bottles Detected",
                            total
                        )

                        st.image(
                            cv2.cvtColor(
                                result_image,
                                cv2.COLOR_BGR2RGB
                            ),
                            caption="SmartCount AI Result",
                            use_container_width=True
                        )

                    except Exception as error:

                        st.error(
                            f"Detection failed: {error}"
                        )


# ==================================================
# 9. LIVE CAMERA
# ==================================================

with camera_tab:

    st.subheader("Live Bottle Counting")

    camera_choice = st.radio(
        "Select Camera",
        ["Back Camera", "Front Camera"],
        horizontal=True,
        key="camera_choice"
    )

    facing_mode = (
        "environment"
        if camera_choice == "Back Camera"
        else "user"
    )

    st.info(
        "Tap START to begin live counting. "
        "Allow camera permission when requested."
    )

    webrtc_streamer(
        key=f"smartcount-{facing_mode}",

        video_processor_factory=SmartCountProcessor,

        media_stream_constraints={
            "video": {
                "facingMode": {
                    "ideal": facing_mode
                }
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


# ==================================================
# 10. FOOTER
# ==================================================

st.divider()

st.caption(
    "SmartCount AI | Full Bottle Detection System"
)
