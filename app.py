import streamlit as st
import cv2
import requests
import base64
import time
import av
import threading
import numpy as np

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartCount AI",
    page_icon="📦",
    layout="wide"
)

WORKSPACE = "inventory-5wcwr"

WORKFLOW_ID = (
    "product-detector-nerm5-5-rfdetr-small-t1-"
    "vproduct-detector-nerm5-5-rfdetr-small-t1-logic"
)

API_URL = (
    f"https://serverless.roboflow.com/"
    f"{WORKSPACE}/workflows/{WORKFLOW_ID}"
)

CONFIDENCE_THRESHOLD = 0.60
NMS_IOU_THRESHOLD = 0.45
INFERENCE_INTERVAL = 2.0


# ==========================================
# 2. API KEY
# ==========================================

try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()

except Exception:
    st.error(
        "Roboflow API key not found. "
        "Please check Streamlit Secrets."
    )
    st.stop()


# ==========================================
# 3. IMAGE ENCODING
# ==========================================

def encode_image(image):

    success, buffer = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )

    if not success:
        raise ValueError("Image encoding failed.")

    return base64.b64encode(
        buffer
    ).decode("utf-8")


# ==========================================
# 4. ROBOFLOW API
# ==========================================

def run_inference(image):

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
        timeout=60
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
            "Roboflow returned an unexpected response."
        )

    return predictions


# ==========================================
# 5. CONVERT PREDICTIONS INTO BOXES
# ==========================================

def get_valid_predictions(predictions, image):

    height, width = image.shape[:2]

    boxes = []
    scores = []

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

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))

        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([
            x1,
            y1,
            x2 - x1,
            y2 - y1
        ])

        scores.append(confidence)

    return boxes, scores


# ==========================================
# 6. REMOVE DUPLICATE BOXES
# ==========================================

def apply_nms(boxes, scores):

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        CONFIDENCE_THRESHOLD,
        NMS_IOU_THRESHOLD
    )

    if len(indices) == 0:
        return []

    return np.array(indices).flatten().tolist()


# ==========================================
# 7. DETECT BOTTLES
# ==========================================

def detect_bottles(image):

    predictions = run_inference(image)

    boxes, scores = get_valid_predictions(
        predictions,
        image
    )

    selected_indices = apply_nms(
        boxes,
        scores
    )

    final_predictions = []

    for index in selected_indices:

        x, y, width, height = boxes[index]

        final_predictions.append({
            "x1": x,
            "y1": y,
            "x2": x + width,
            "y2": y + height,
            "confidence": scores[index]
        })

    return final_predictions


# ==========================================
# 8. DRAW RESULTS
# ==========================================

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

        label = f"{confidence * 100:.0f}%"

        cv2.putText(
            output,
            label,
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
        (250, 55),
        (20, 35, 25),
        -1
    )

    cv2.putText(
        output,
        f"Total Bottles: {total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    return output


# ==========================================
# 9. LIVE CAMERA PROCESSOR
# ==========================================

class SmartCountProcessor(VideoProcessorBase):

    def __init__(self):

        self.lock = threading.Lock()

        self.last_inference_time = 0

        self.predictions = []

        self.status = "Waiting for camera..."

        self.error_message = ""

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        current_time = time.time()

        if (
            current_time - self.last_inference_time
            >= INFERENCE_INTERVAL
        ):

            self.last_inference_time = current_time

            try:

                new_predictions = detect_bottles(
                    image
                )

                with self.lock:

                    self.predictions = new_predictions

                    self.status = "Detection active"

                    self.error_message = ""

            except Exception as error:

                with self.lock:

                    self.status = "Detection failed"

                    self.error_message = str(error)

        with self.lock:

            current_predictions = list(
                self.predictions
            )

            current_status = self.status

            current_error = self.error_message

        output = draw_detections(
            image,
            current_predictions
        )

        if current_status != "Detection active":

            cv2.putText(
                output,
                current_status,
                (15, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# ==========================================
# 10. APP HEADER
# ==========================================

st.title("📦 SmartCount AI")

st.caption(
    "AI-powered full bottle and container counting"
)

st.divider()


# ==========================================
# 11. TABS
# ==========================================

upload_tab, camera_tab = st.tabs([
    "📁 Upload Image",
    "📷 Live Camera"
])


# ==========================================
# 12. UPLOAD IMAGE
# ==========================================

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

            st.error("Unable to open this image.")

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
                    "Counting bottles..."
                ):

                    try:

                        # One full-image request.
                        # No four-tile processing.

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


# ==========================================
# 13. LIVE CAMERA
# ==========================================

with camera_tab:

    st.subheader("Live Bottle Counting")

    camera_choice = st.radio(
        "Select Camera",
        [
            "Back Camera",
            "Front Camera"
        ],
        horizontal=True,
        key="camera_choice"
    )

    facing_mode = (
        "environment"
        if camera_choice == "Back Camera"
        else "user"
    )

    st.info(
        "Tap START and allow camera permission "
        "in your browser."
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


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "SmartCount AI | Full Bottle Detection System"
)
