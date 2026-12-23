
import streamlit as st
import cv2
import requests
import base64
import time
import numpy as np
import threading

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

CONFIDENCE_THRESHOLD = 0.30

INFERENCE_INTERVAL = 1.0


# -----------------------------
# SECURE API KEY
# -----------------------------

try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()
except Exception:
    API_KEY = ""


# -----------------------------
# SINGLE IMAGE INFERENCE
# -----------------------------

def run_inference(image, api_key):

    success, buffer = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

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
# CALCULATE BOX OVERLAP
# -----------------------------

def calculate_iou(a, b):

    ax1 = a["x"] - a["width"] / 2
    ay1 = a["y"] - a["height"] / 2
    ax2 = a["x"] + a["width"] / 2
    ay2 = a["y"] + a["height"] / 2

    bx1 = b["x"] - b["width"] / 2
    by1 = b["y"] - b["height"] / 2
    bx2 = b["x"] + b["width"] / 2
    by2 = b["y"] + b["height"] / 2

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    area_a = a["width"] * a["height"]
    area_b = b["width"] * b["height"]

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


# -----------------------------
# REMOVE DUPLICATE BOXES
# -----------------------------

def remove_duplicates(predictions):

    candidates = [
        p.copy()
        for p in predictions
        if p.get("confidence", 0) >= CONFIDENCE_THRESHOLD
    ]

    candidates.sort(
        key=lambda p: p.get("confidence", 0),
        reverse=True
    )

    final_predictions = []

    for candidate in candidates:

        duplicate = False

        for kept in final_predictions:

            # Calculate box overlap
            iou = calculate_iou(candidate, kept)

            # Candidate box coordinates
            ax1 = candidate["x"] - candidate["width"] / 2
            ay1 = candidate["y"] - candidate["height"] / 2
            ax2 = candidate["x"] + candidate["width"] / 2
            ay2 = candidate["y"] + candidate["height"] / 2

            # Existing box coordinates
            bx1 = kept["x"] - kept["width"] / 2
            by1 = kept["y"] - kept["height"] / 2
            bx2 = kept["x"] + kept["width"] / 2
            by2 = kept["y"] + kept["height"] / 2

            intersection_width = max(
                0,
                min(ax2, bx2) - max(ax1, bx1)
            )

            intersection_height = max(
                0,
                min(ay2, by2) - max(ay1, by1)
            )

            intersection = (
                intersection_width *
                intersection_height
            )

            area_candidate = (
                candidate["width"] *
                candidate["height"]
            )

            area_kept = (
                kept["width"] *
                kept["height"]
            )

            smaller_area = min(
                area_candidate,
                area_kept
            )

            containment = (
                intersection / smaller_area
                if smaller_area > 0 else 0
            )

            # Remove highly overlapping duplicate boxes
            if iou > 0.45 or containment > 0.85:

                duplicate = True
                break

        if not duplicate:
            final_predictions.append(candidate)

    return final_predictions


# -----------------------------
# ROBOFLOW DETECTION FUNCTION
# -----------------------------

def detect_bottles(image, api_key, tiled=False):

    if not tiled:

        predictions = run_inference(
            image,
            api_key
        )

        return remove_duplicates(predictions)

    height, width = image.shape[:2]

    # Four overlapping sections
    tile_width = int(width * 0.55)
    tile_height = int(height * 0.55)

    x_positions = [
        0,
        width - tile_width
    ]

    y_positions = [
        0,
        height - tile_height
    ]

    all_predictions = []

    for y0 in y_positions:

        for x0 in x_positions:

            crop = image[
                y0:y0 + tile_height,
                x0:x0 + tile_width
            ]

            predictions = run_inference(
                crop,
                api_key
            )

            for item in predictions:

                new_item = item.copy()

                # Convert tile coordinates to full image coordinates
                new_item["x"] = item["x"] + x0
                new_item["y"] = item["y"] + y0

                all_predictions.append(new_item)

    # Remove duplicate detections
    final_predictions = remove_duplicates(
        all_predictions
    )

    return final_predictions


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

        # Thin green bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            1
        )

        # Smaller confidence label
        cv2.putText(
            image,
            f"Bottle {confidence:.2f}",
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 255, 0),
            1
        )

        total += 1

    # Total count overlay
    cv2.putText(
        image,
        f"Total Bottles: {total}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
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

        self.lock = threading.Lock()

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        current_time = time.monotonic()

        if (
            current_time - self.last_inference
            >= INFERENCE_INTERVAL
        ):

            self.last_inference = current_time

            try:

                new_predictions = detect_bottles(
                    image,
                    self.api_key,
                    tiled=False
                )

                with self.lock:

                    self.predictions = new_predictions

                    self.status = (
                        "Detection active | "
                        f"Raw predictions: {len(new_predictions)}"
                    )

            except Exception as error:

                # Retain previous successful detections
                with self.lock:

                    self.status = (
                        f"API ERROR: {str(error)[:55]}"
                    )

                print(
                    "Detection error:",
                    error
                )

        with self.lock:

            current_predictions = list(
                self.predictions
            )

            current_status = self.status

        result_image, total = draw_detections(
            image,
            current_predictions
        )

        cv2.putText(
            result_image,
            current_status[:75],
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1
        )

        return frame.from_ndarray(
            result_image,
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
# API KEY CHECK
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
        "Allow camera permission. "
        "Point your camera at the bottles "
        "for automatic detection."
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

            st.error(
                "Unable to read this image."
            )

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
                    "SmartCount AI is detecting bottles in four sections..."
                ):

                    try:

                        predictions = detect_bottles(
                            image,
                            API_KEY,
                            tiled=True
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
