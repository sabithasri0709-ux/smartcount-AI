
import streamlit as st
import cv2
import requests
import base64
import time
import av
import numpy as np

from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from threading import Lock


# ==========================================
# 1. SMARTCOUNT AI CONFIGURATION
# ==========================================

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
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartCount AI",
    page_icon="📦",
    layout="wide"
)

st.title("📦 SmartCount AI")
st.caption("AI-powered full bottle counting system")


# ==========================================
# 3. LOAD API KEY
# ==========================================

try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()

except Exception:
    st.error(
        "Roboflow API key not found. "
        "Please configure ROBOFLOW_API_KEY "
        "in Streamlit Secrets."
    )
    st.stop()


# ==========================================
# 4. ROBOFLOW INFERENCE
# ==========================================

def run_inference(image, api_key):

    success, buffer = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )

    if not success:
        raise ValueError("Unable to encode image.")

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
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    predictions = (
        result["outputs"][0]
        ["predictions"]["predictions"]
    )

    return predictions


# ==========================================
# 5. BOX GEOMETRY
# ==========================================

def get_box_coordinates(pred):

    x = float(pred["x"])
    y = float(pred["y"])

    w = float(pred["width"])
    h = float(pred["height"])

    return (
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    )


def calculate_overlap(box1, box2):

    ax1, ay1, ax2, ay2 = get_box_coordinates(box1)
    bx1, by1, bx2, by2 = get_box_coordinates(box2)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)

    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    area1 = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area2 = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area1 + area2 - intersection

    iou = (
        intersection / union
        if union > 0 else 0
    )

    smaller_area = min(area1, area2)

    containment = (
        intersection / smaller_area
        if smaller_area > 0 else 0
    )

    return iou, containment


# ==========================================
# 6. SMART DUPLICATE REMOVAL
# ==========================================

def remove_duplicates(predictions):

    candidates = []

    for pred in predictions:

        confidence = float(
            pred.get("confidence", 0)
        )

        width = float(pred.get("width", 0))
        height = float(pred.get("height", 0))

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        if width <= 0 or height <= 0:
            continue

        area = width * height

        # Slightly favour complete-bottle-sized boxes
        priority = confidence * (
            1 + 0.05 * np.log1p(area / 1000)
        )

        candidates.append(
            (priority, pred)
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    final_predictions = []

    for priority, candidate in candidates:

        duplicate = False

        for existing in final_predictions:

            iou, containment = calculate_overlap(
                candidate,
                existing
            )

            # Similar or heavily overlapping boxes
            if iou >= 0.40:

                duplicate = True
                break

            # Smaller boxes inside a larger bottle box
            if containment >= 0.85:

                duplicate = True
                break

        if not duplicate:
            final_predictions.append(candidate)

    return final_predictions


# ==========================================
# 7. FULL IMAGE DETECTION
# ==========================================

def detect_bottles(image, api_key, tiled=False):

    if not tiled:

        predictions = run_inference(
            image,
            api_key
        )

        return remove_duplicates(predictions)

    height, width = image.shape[:2]

    tile_width = max(1, int(width * 0.55))
    tile_height = max(1, int(height * 0.55))

    x_positions = sorted(set([
        0,
        max(0, width - tile_width)
    ]))

    y_positions = sorted(set([
        0,
        max(0, height - tile_height)
    ]))

    all_predictions = []

    for y_start in y_positions:

        for x_start in x_positions:

            tile = image[
                y_start:y_start + tile_height,
                x_start:x_start + tile_width
            ]

            if tile.size == 0:
                continue

            tile_predictions = run_inference(
                tile,
                api_key
            )

            for prediction in tile_predictions:

                adjusted = prediction.copy()

                adjusted["x"] = (
                    float(prediction["x"]) + x_start
                )

                adjusted["y"] = (
                    float(prediction["y"]) + y_start
                )

                all_predictions.append(adjusted)

    return remove_duplicates(all_predictions)


# ==========================================
# 8. DRAW DETECTION BOXES
# ==========================================

def draw_detections(image, predictions):

    output = image.copy()

    total = 0

    for pred in predictions:

        confidence = float(
            pred.get("confidence", 0)
        )

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        x = float(pred["x"])
        y = float(pred["y"])

        w = float(pred["width"])
        h = float(pred["height"])

        x1 = max(0, int(x - w / 2))
        y1 = max(0, int(y - h / 2))

        x2 = min(
            output.shape[1] - 1,
            int(x + w / 2)
        )

        y2 = min(
            output.shape[0] - 1,
            int(y + h / 2)
        )

        if x2 <= x1 or y2 <= y1:
            continue

        # Bright green bounding box
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        label = f"Bottle {confidence:.2f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )
        )

        label_y = max(
            text_height + 10,
            y1
        )

        # Green label background
        cv2.rectangle(
            output,
            (
                x1,
                label_y - text_height - 10
            ),
            (
                x1 + text_width + 10,
                label_y + baseline
            ),
            (0, 255, 0),
            -1
        )

        # Black text
        cv2.putText(
            output,
            label,
            (x1 + 5, label_y - 5),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

        total += 1

    # Total count overlay
    cv2.rectangle(
        output,
        (10, 10),
        (330, 70),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        f"TOTAL BOTTLES: {total}",
        (20, 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

    return output, total


# ==========================================
# 9. LIVE CAMERA PROCESSOR
# ==========================================

class SmartCountProcessor(VideoProcessorBase):

    def __init__(self):

        self.api_key = API_KEY

        self.predictions = []

        self.last_inference_time = 0

        self.lock = Lock()

        self.status = "Starting camera..."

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

                predictions = detect_bottles(
                    image,
                    self.api_key,
                    tiled=False
                )

                with self.lock:

                    self.predictions = predictions

                    self.status = "Detection active"

            except Exception as error:

                with self.lock:

                    self.status = "Detection error"

                print(
                    "Camera detection error:",
                    error
                )

        with self.lock:

            current_predictions = list(
                self.predictions
            )

            current_status = self.status

        output, total = draw_detections(
            image,
            current_predictions
        )

        cv2.putText(
            output,
            current_status,
            (10, output.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# ==========================================
# 10. MODE SELECTION
# ==========================================

mode = st.radio(
    "Choose Detection Mode",
    [
        "Upload Image",
        "Live Camera"
    ],
    horizontal=True
)


# ==========================================
# 11. UPLOAD IMAGE MODE
# ==========================================

if mode == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload your bottle image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        image_array = np.array(image)

        image_bgr = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2BGR
        )

        st.subheader("Original Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "🔴 Count Bottles",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Detecting bottles... Please wait."
                ):

                    predictions = detect_bottles(
                        image_bgr,
                        API_KEY,
                        tiled=True
                    )

                    output, total = draw_detections(
                        image_bgr,
                        predictions
                    )

                st.success(
                    "Detection completed!"
                )

                st.metric(
                    "Total Bottles Detected",
                    total
                )

                st.subheader(
                    "Detection Result"
                )

                st.image(
                    output,
                    channels="BGR",
                    use_container_width=True
                )

            except Exception as error:

                st.error(
                    f"Detection failed: {error}"
                )


# ==========================================
# 12. LIVE CAMERA MODE
# ==========================================

elif mode == "Live Camera":

    camera_choice = st.radio(
        "Select Camera",
        [
            "Back Camera",
            "Front Camera"
        ],
        horizontal=True
    )

    facing_mode = (
        "environment"
        if camera_choice == "Back Camera"
        else "user"
    )

    st.info(
        "Start the camera and point it "
        "towards the bottles."
    )

    webrtc_streamer(
        key="smartcount-camera",

        video_processor_factory=SmartCountProcessor,

        rtc_configuration={
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        },

        media_stream_constraints={
            "video": {
                "facingMode": facing_mode
            },
            "audio": False
        },

        async_processing=True
    )

    st.caption(
        "Live camera uses full-frame detection."
    )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "SmartCount AI | Full Bottle Detection System"
)
