import streamlit as st
import cv2
import requests
import base64
import time
import av
import threading
import numpy as np
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SmartCount AI",
    page_icon="📦",
    layout="wide"
)

st.title("📦 SmartCount AI")
st.caption("AI-powered full bottle and container counting")


# =========================================================
# 2. ROBOFLOW CONFIGURATION
# =========================================================

WORKSPACE = "inventory-5wcwr"
WORKFLOW_ID = (
    "product-detector-nerm5-5-rfdetr-small-t1-"
    "vproduct-detector-nerm5-5-rfdetr-small-t1-logic"
)

API_URL = (
    f"https://serverless.roboflow.com/"
    f"{WORKSPACE}/workflows/{WORKFLOW_ID}"
)

CONFIDENCE_THRESHOLD = 0.25

# Image upload: smaller overlapping crops can help find small bottles.
TILE_SIZE = 800
TILE_OVERLAP = 0.20

# Live camera uses one full-frame request at a slower interval
# to avoid sending too many requests from the phone camera.
LIVE_INTERVAL = 3.0
LIVE_MAX_WIDTH = 960


try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()
except Exception:
    st.error("ROBOFLOW_API_KEY is missing from Streamlit Secrets.")
    st.stop()


# =========================================================
# 3. IMAGE HELPERS
# =========================================================

def encode_image(image):
    success, buffer = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )
    if not success:
        raise ValueError("Unable to encode image.")
    return base64.b64encode(buffer).decode("utf-8")


def get_tile_starts(length, tile_size, overlap):
    """Return tile start positions that cover the full dimension."""
    if length <= tile_size:
        return [0]

    stride = max(1, int(tile_size * (1 - overlap)))
    starts = list(range(0, max(1, length - tile_size + 1), stride))
    last_start = length - tile_size

    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    return sorted(set(starts))


def make_tiles(image, tile_size=TILE_SIZE, overlap=TILE_OVERLAP):
    """Create overlapping tiles and retain each tile's original offset."""
    height, width = image.shape[:2]

    tile_w = min(tile_size, width)
    tile_h = min(tile_size, height)

    x_starts = get_tile_starts(width, tile_w, overlap)
    y_starts = get_tile_starts(height, tile_h, overlap)

    tiles = []
    for y in y_starts:
        for x in x_starts:
            tile = image[y:y + tile_h, x:x + tile_w]
            tiles.append((tile, x, y))

    return tiles


# =========================================================
# 4. ROBOFLOW INFERENCE
# =========================================================

def infer_one_image(image):
    """Send one image/crop to the existing Roboflow workflow."""
    payload = {
        "api_key": API_KEY,
        "inputs": {
            "image": {
                "type": "base64",
                "value": encode_image(image)
            }
        }
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=(15, 90)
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
            "Roboflow returned an unexpected response. "
            "Check that the workflow output still contains "
            "'predictions' -> 'predictions'."
        )

    height, width = image.shape[:2]
    parsed = []

    for item in predictions:
        confidence = float(item.get("confidence", 0))
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        cx = float(item["x"])
        cy = float(item["y"])
        box_w = float(item["width"])
        box_h = float(item["height"])

        x1 = max(0, min(int(round(cx - box_w / 2)), width - 1))
        y1 = max(0, min(int(round(cy - box_h / 2)), height - 1))
        x2 = max(0, min(int(round(cx + box_w / 2)), width - 1))
        y2 = max(0, min(int(round(cy + box_h / 2)), height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        parsed.append({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "confidence": confidence
        })

    return parsed


# =========================================================
# 5. DUPLICATE MERGING FOR OVERLAPPING TILES
# =========================================================

def box_iou(a, b):
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    intersection = iw * ih

    area_a = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    area_b = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def is_duplicate(a, b):
    """
    Conservative duplicate check.
    A high overlap is required so adjacent, tightly packed bottles
    are less likely to be mistakenly merged.
    """
    if box_iou(a, b) >= 0.60:
        return True

    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]))
    area_b = max(1, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))

    smaller_area = min(area_a, area_b)
    containment = intersection / smaller_area

    # Only merge near-identical/contained boxes when their centers
    # are also close. This is deliberately conservative.
    if containment >= 0.88:
        acx = (a["x1"] + a["x2"]) / 2
        acy = (a["y1"] + a["y2"]) / 2
        bcx = (b["x1"] + b["x2"]) / 2
        bcy = (b["y1"] + b["y2"]) / 2

        distance = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
        scale = max(
            1.0,
            min(
                a["x2"] - a["x1"],
                a["y2"] - a["y1"],
                b["x2"] - b["x1"],
                b["y2"] - b["y1"]
            )
        )
        return distance <= 0.25 * scale

    return False


def remove_tile_duplicates(predictions):
    """Keep the highest-confidence copy of detections repeated across tiles."""
    ordered = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    kept = []
    for candidate in ordered:
        if any(is_duplicate(candidate, existing) for existing in kept):
            continue
        kept.append(candidate)

    return kept


def detect_bottles_tiled(image):
    """
    Run the existing model over overlapping image crops,
    map each crop's boxes back to the full image, then merge duplicates.
    """
    all_predictions = []
    tiles = make_tiles(image)

    for tile, offset_x, offset_y in tiles:
        tile_predictions = infer_one_image(tile)

        for prediction in tile_predictions:
            all_predictions.append({
                "x1": prediction["x1"] + offset_x,
                "y1": prediction["y1"] + offset_y,
                "x2": prediction["x2"] + offset_x,
                "y2": prediction["y2"] + offset_y,
                "confidence": prediction["confidence"]
            })

    height, width = image.shape[:2]
    for prediction in all_predictions:
        prediction["x1"] = max(0, min(prediction["x1"], width - 1))
        prediction["y1"] = max(0, min(prediction["y1"], height - 1))
        prediction["x2"] = max(0, min(prediction["x2"], width - 1))
        prediction["y2"] = max(0, min(prediction["y2"], height - 1))

    return remove_tile_duplicates(all_predictions), len(tiles)


# =========================================================
# 6. DRAW RESULTS
# =========================================================

def draw_detections(image, predictions, title="Total Bottles"):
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
            2
        )

        cv2.putText(
            output,
            f"{confidence:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 220, 100),
            1,
            cv2.LINE_AA
        )

    total = len(predictions)
    label = f"{title}: {total}"

    cv2.rectangle(output, (10, 10), (330, 58), (20, 35, 25), -1)
    cv2.putText(
        output,
        label,
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return output


# =========================================================
# 7. LIVE CAMERA PROCESSOR
# =========================================================

class SmartCountProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.latest_frame = None
        self.predictions = []
        self.status = "Waiting for camera frames"
        self.error_message = ""
        self.last_inference_time = 0.0
        self.last_frame_shape = None

        self.worker = threading.Thread(
            target=self.inference_worker,
            daemon=True
        )
        self.worker.start()

    def inference_worker(self):
        session = requests.Session()

        while not self.stop_event.is_set():
            now = time.time()

            if now - self.last_inference_time >= LIVE_INTERVAL:
                with self.lock:
                    frame = (
                        self.latest_frame.copy()
                        if self.latest_frame is not None
                        else None
                    )

                if frame is not None:
                    self.last_inference_time = now

                    try:
                        # Keep live requests lighter and faster.
                        h, w = frame.shape[:2]
                        if w > LIVE_MAX_WIDTH:
                            new_h = int(h * LIVE_MAX_WIDTH / w)
                            frame = cv2.resize(
                                frame,
                                (LIVE_MAX_WIDTH, new_h),
                                interpolation=cv2.INTER_AREA
                            )

                        predictions = infer_one_image(frame)

                        with self.lock:
                            self.predictions = predictions
                            self.status = "Live detection active"
                            self.error_message = ""

                    except Exception as exc:
                        with self.lock:
                            self.status = "Inference error"
                            self.error_message = str(exc)[:140]

            self.stop_event.wait(0.1)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        with self.lock:
            self.latest_frame = image.copy()
            predictions = list(self.predictions)
            status = self.status
            error_message = self.error_message

        # If the camera frame dimensions changed, old coordinates
        # may no longer line up. Hide old boxes until new inference arrives.
        if self.last_frame_shape != image.shape[:2]:
            self.last_frame_shape = image.shape[:2]
            predictions = []

        output = draw_detections(
            image,
            predictions,
            title="Live Bottles"
        )

        cv2.putText(
            output,
            status,
            (15, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
            cv2.LINE_AA
        )

        if error_message:
            cv2.putText(
                output,
                error_message[:100],
                (15, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
                cv2.LINE_AA
            )

        return av.VideoFrame.from_ndarray(output, format="bgr24")

    def on_ended(self):
        self.stop_event.set()


# =========================================================
# 8. TABS
# =========================================================

upload_tab, camera_tab = st.tabs([
    "📁 Upload Image",
    "📷 Live Camera"
])


# =========================================================
# 9. IMAGE UPLOAD AND TILED COUNTING
# =========================================================

with upload_tab:
    st.subheader("Upload Inventory Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="inventory_upload"
    )

    if uploaded_file is not None:
        file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error("Unable to read this image.")
        else:
            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                caption="Original Image",
                use_container_width=True
            )

            st.caption(
                "Dense-image mode: the image is split into overlapping "
                "sections before detections are combined."
            )

            if st.button(
                "🔍 Count Bottles",
                type="primary",
                use_container_width=True
            ):
                try:
                    with st.spinner(
                        "Scanning overlapping image sections. "
                        "This may take a little longer..."
                    ):
                        predictions, tile_count = detect_bottles_tiled(image)

                    result_image = draw_detections(image, predictions)
                    total = len(predictions)

                    st.success("Detection completed!")
                    st.metric("Total Bottles Detected", total)
                    st.caption(
                        f"Processed {tile_count} overlapping image section(s). "
                        "Compare the boxes with the actual bottles; tiled "
                        "detection can still miss or duplicate objects."
                    )
                    st.image(
                        cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB),
                        caption="SmartCount AI – Tiled Detection Result",
                        use_container_width=True
                    )

                except requests.exceptions.HTTPError as exc:
                    details = ""
                    if exc.response is not None:
                        details = exc.response.text[:500]
                    st.error(f"Roboflow HTTP error: {exc}\n{details}")
                except Exception as exc:
                    st.error(f"Detection failed: {exc}")


# =========================================================
# 10. LIVE CAMERA
# =========================================================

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
        "Tap START, allow Chrome camera permission, and keep this tab open. "
        "Live counting checks a frame about every 3 seconds."
    )

    webrtc_ctx = webrtc_streamer(
        key=f"smartcount-live-{facing_mode}",
        video_processor_factory=SmartCountProcessor,
        media_stream_constraints={
            "video": {
                "facingMode": {"ideal": facing_mode},
                "width": {"ideal": 1280},
                "height": {"ideal": 720}
            },
            "audio": False
        },
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },
        async_processing=True,
        video_html_attrs={
            "autoPlay": True,
            "controls": False,
            "playsInline": True
        }
    )

    if webrtc_ctx.state.playing:
        st.success("Camera stream connected. Waiting for bottle detections...")
    else:
        st.warning(
            "Camera is not connected yet. If START does not connect: "
            "open the deployed HTTPS site in Chrome, allow Camera permission "
            "for the site, close other apps using the camera, then refresh "
            "and try again. Some mobile/Wi-Fi networks block WebRTC media "
            "connections; a TURN relay may be required for those networks."
        )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()
st.caption("SmartCount AI | Full Bottle Detection System")
