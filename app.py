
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
# 1. APP CONFIGURATION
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

CONFIDENCE_THRESHOLD = 0.50
INFERENCE_INTERVAL = 1.0


# ==========================================
# 2. GET API KEY FROM STREAMLIT SECRETS
# ==========================================

try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()
except Exception:
    st.error(
        "Roboflow API key is missing. "
        "Add ROBOFLOW_API_KEY in Streamlit Secrets."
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
        raise ValueError("Could not encode image.")

    return base64.b64encode(
        buffer
    ).decode("utf-8")


# ==========================================
# 4. ROBOFLOW INFERENCE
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
        timeout=120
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

    return predictions


# ==========================================
# 5. BOX UTILITIES
# ==========================================

def prediction_to_box(prediction):

    x = float(prediction["x"])
    y = float(prediction["y"])
    width = float(prediction["width"])
    height = float(prediction["height"])

    return [
        x - width / 2,
        y - height / 2,
        x + width / 2,
        y + height / 2
    ]


def box_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (
        max(0, box_a[2] - box_a[0]) *
        max(0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0, box_b[2] - box_b[0]) *
        max(0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0

    return intersection / union


# ==========================================
# 6. REMOVE DUPLICATES BETWEEN TILES
# ==========================================

def remove_tile_duplicates(predictions):

    predictions = sorted(
        predictions,
        key=lambda item: item["confidence"],
        reverse=True
    )

    kept = []

    for current in predictions:

        current_box = current["box"]
        duplicate = False

        for previous in kept:

            # Never remove detections from the same tile.
            if current["tile_id"] == previous["tile_id"]:
                continue

            previous_box = previous["box"]

            iou = box_iou(
                current_box,
                previous_box
            )

            cx1 = (current_box[0] + current_box[2]) / 2
            cy1 = (current_box[1] + current_box[3]) / 2

            cx2 = (previous_box[0] + previous_box[2]) / 2
            cy2 = (previous_box[1] + previous_box[3]) / 2

            width1 = current_box[2] - current_box[0]
            height1 = current_box[3] - current_box[1]

            width2 = previous_box[2] - previous_box[0]
            height2 = previous_box[3] - previous_box[1]

            close_centres = (
                abs(cx1 - cx2) < 0.25 * min(width1, width2)
                and
                abs(cy1 - cy2) < 0.25 * min(height1, height2)
            )

            similar_size = (
                0.65 < width1 / max(width2, 1) < 1.55
                and
                0.65 < height1 / max(height2, 1) < 1.55
            )

            if iou >= 0.40 or (
                close_centres and similar_size
            ):
                duplicate = True
                break

        if not duplicate:
            kept.append(current)

    return kept


# ==========================================
# 7. FULL IMAGE DETECTION
# ==========================================

def detect_full_image(image):

    height, width = image.shape[:2]

    predictions = run_inference(image)

    final_predictions = []

    for prediction in predictions:

        confidence = float(
            prediction.get("confidence", 0)
        )

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        box = prediction_to_box(prediction)

        final_predictions.append({
            "box": box,
            "confidence": confidence
        })

    return final_predictions


# ==========================================
# 8. TILED IMAGE DETECTION
# ==========================================

def detect_tiled_image(image):

    height, width = image.shape[:2]

    tile_width = int(width * 0.60)
    tile_height = int(height * 0.60)

    x_positions = [
        0,
        max(0, width - tile_width)
    ]

    y_positions = [
        0,
        max(0, height - tile_height)
    ]

    all_predictions = []

    tile_id = 0

    for y_start in y_positions:

        for x_start in x_positions:

            x_end = min(
                x_start + tile_width,
                width
            )

            y_end = min(
                y_start + tile_height,
                height
            )

            tile = image[
                y_start:y_end,
                x_start:x_end
            ]

            if tile.size == 0:
                tile_id += 1
                continue

            predictions = run_inference(tile)

            for prediction in predictions:

                confidence = float(
                    prediction.get("confidence", 0)
                )

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                box = prediction_to_box(prediction)

                # Convert tile coordinates to full image coordinates.
                box[0] += x_start
                box[2] += x_start
                box[1] += y_start
                box[3] += y_start

                # Keep boxes inside the original image.
                box[0] = max(0, min(box[0], width))
                box[2] = max(0, min(box[2], width))
                box[1] = max(0, min(box[1], height))
                box[3] = max(0, min(box[3], height))

                all_predictions.append({
                    "box": box,
                    "confidence": confidence,
                    "tile_id": tile_id
                })

            tile_id += 1

    return remove_tile_duplicates(all_predictions)


# ==========================================
# 9. DRAW DETECTIONS
# ==========================================

def draw_detections(image, predictions):

    output = image.copy()

    for prediction in predictions:

        box = prediction["box"]

        x1, y1, x2, y2 = [
            int(value) for value in box
        ]

        confidence = prediction["confidence"]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            1
        )

        label = f"Full bottle {confidence:.2f}"

        cv2.putText(
            output,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 255, 0),
            1
        )

    total = len(predictions)

    cv2.rectangle(
        output,
        (10, 10),
        (230, 55),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        f"Total Bottles: {total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2
    )

    return output


# ==========================================
# 10. LIVE CAMERA PROCESSOR
# ==========================================

class SmartCountProcessor(VideoProcessorBase):

    def __init__(self):

        self.lock = threading.Lock()

        self.last_inference_time = 0

        self.last_predictions = []

        self.status = "Starting camera..."

        self.last_error = ""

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

                predictions = detect_full_image(image)

                with self.lock:
                    self.last_predictions = predictions
                    self.status = "Detection active"
                    self.last_error = ""

            except Exception as error:

                with self.lock:
                    self.status = "Detection error"
                    self.last_error = str(error)

        with self.lock:

            predictions = list(
                self.last_predictions
            )

            status = self.status

        output = draw_detections(
            image,
            predictions
        )

        if status != "Detection active":

            cv2.putText(
                output,
                status,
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
# 11. APP DESIGN
# ==========================================

st.title("📦 SmartCount AI")

st.caption(
    "AI-powered full bottle and container counting"
)

st.divider()

upload_tab, camera_tab = st.tabs([
    "📁 Upload Image",
    "📷 Live Camera"
])


# ==========================================
# 12. IMAGE UPLOAD
# ==========================================

with upload_tab:

    st.subheader("Upload your inventory image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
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
                    "Analyzing image with SmartCount AI..."
                ):

                    try:

                        predictions = detect_tiled_image(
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
        "Choose camera",
        ["Back Camera", "Front Camera"],
        horizontal=True
    )

    facing_mode = (
        "environment"
        if camera_choice == "Back Camera"
        else "user"
    )

    st.info(
        "Allow camera permission when your browser asks."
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
