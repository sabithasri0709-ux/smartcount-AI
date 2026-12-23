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
# SMARTCOUNT AI - STABLE SINGLE-FRAME INFERENCE VERSION
# Uses the existing Roboflow V5 workflow. No retraining.
# =========================================================

st.set_page_config(
    page_title="SmartCount AI",
    page_icon="📦",
    layout="wide"
)

st.title("📦 SmartCount AI")
st.caption("AI-powered full bottle and container counting")


# -------------------- ROBOFLOW SETTINGS --------------------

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

# Live inference: one request every 2.5 seconds.
LIVE_INTERVAL = 2.5
LIVE_MAX_WIDTH = 1280

try:
    API_KEY = st.secrets["ROBOFLOW_API_KEY"].strip()
except Exception:
    st.error("ROBOFLOW_API_KEY is missing from Streamlit Secrets.")
    st.stop()


# -------------------- IMAGE ENCODING --------------------

def encode_image(image):
    ok, buffer = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), 92]
    )
    if not ok:
        raise ValueError("Could not encode image.")
    return base64.b64encode(buffer).decode("utf-8")


# -------------------- ROBOFLOW REQUEST --------------------

def infer_image(image):
    """One request for the complete image/frame."""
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
        timeout=(10, 45)
    )
    response.raise_for_status()
    data = response.json()

    try:
        raw_predictions = (
            data["outputs"][0]["predictions"]["predictions"]
        )
    except (KeyError, IndexError, TypeError):
        raise ValueError(
            "Unexpected Roboflow response. Expected "
            "outputs[0].predictions.predictions."
        )

    h, w = image.shape[:2]
    predictions = []

    for item in raw_predictions:
        confidence = float(item.get("confidence", 0.0))
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        cx = float(item["x"])
        cy = float(item["y"])
        bw = float(item["width"])
        bh = float(item["height"])

        x1 = max(0, min(int(round(cx - bw / 2)), w - 1))
        y1 = max(0, min(int(round(cy - bh / 2)), h - 1))
        x2 = max(0, min(int(round(cx + bw / 2)), w - 1))
        y2 = max(0, min(int(round(cy + bh / 2)), h - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        predictions.append({
            "x1": x1, "y1": y1,
            "x2": x2, "y2": y2,
            "confidence": confidence
        })

    return predictions


# -------------------- CONSERVATIVE DUPLICATE FILTER --------------------

def iou(a, b):
    xx1 = max(a["x1"], b["x1"])
    yy1 = max(a["y1"], b["y1"])
    xx2 = min(a["x2"], b["x2"])
    yy2 = min(a["y2"], b["y2"])

    inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    area_a = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    area_b = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def suppress_same_bottle_duplicates(predictions):
    """
    Conservative NMS for repeated boxes on the same full image.
    Only strongly overlapping boxes are removed. Nearby separate
    bottles should remain separate. This cannot fix model misses.
    """
    ordered = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    kept = []
    for candidate in ordered:
        duplicate = False
        for existing in kept:
            if iou(candidate, existing) >= 0.55:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return kept


def detect_bottles(image):
    raw = infer_image(image)
    return suppress_same_bottle_duplicates(raw)


# -------------------- DRAW RESULTS --------------------

def draw_detections(image, predictions, title="Total Bottles"):
    output = image.copy()

    for p in predictions:
        x1, y1 = p["x1"], p["y1"]
        x2, y2 = p["x2"], p["y2"]

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 100), 2)
        cv2.putText(
            output,
            f'{p["confidence"]:.2f}',
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 220, 100),
            1,
            cv2.LINE_AA
        )

    label = f"{title}: {len(predictions)}"
    cv2.rectangle(output, (8, 8), (330, 58), (20, 35, 25), -1)
    cv2.putText(
        output,
        label,
        (18, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )
    return output


# =========================================================
# LIVE CAMERA PROCESSOR
# =========================================================

class SmartCountProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.latest_frame = None
        self.predictions = []
        self.status = "Camera connected - waiting for frame"
        self.error_message = ""
        self.last_inference_time = 0.0
        self.frame_received = False
        self.frame_size = None
        self.inference_count = 0

        self.worker = threading.Thread(
            target=self.inference_worker,
            daemon=True
        )
        self.worker.start()

    def inference_worker(self):
        # A dedicated Session reuses HTTP connections.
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
                        original_h, original_w = frame.shape[:2]

                        # Keep the frame's aspect ratio.
                        scale = min(
                            1.0,
                            LIVE_MAX_WIDTH / float(original_w)
                        )

                        if scale < 1.0:
                            infer_w = max(1, int(round(original_w * scale)))
                            infer_h = max(1, int(round(original_h * scale)))
                            inference_frame = cv2.resize(
                                frame,
                                (infer_w, infer_h),
                                interpolation=cv2.INTER_AREA
                            )
                        else:
                            inference_frame = frame

                        found = detect_bottles(inference_frame)

                        # Convert boxes back to camera-frame coordinates.
                        if scale < 1.0:
                            for p in found:
                                p["x1"] = int(round(p["x1"] / scale))
                                p["y1"] = int(round(p["y1"] / scale))
                                p["x2"] = int(round(p["x2"] / scale))
                                p["y2"] = int(round(p["y2"] / scale))

                                p["x1"] = max(0, min(p["x1"], original_w - 1))
                                p["x2"] = max(0, min(p["x2"], original_w - 1))
                                p["y1"] = max(0, min(p["y1"], original_h - 1))
                                p["y2"] = max(0, min(p["y2"], original_h - 1))

                        with self.lock:
                            self.predictions = found
                            self.inference_count += 1
                            self.status = (
                                f"Detection active | "
                                f"{len(found)} bottles | "
                                f"Checks: {self.inference_count}"
                            )
                            self.error_message = ""

                    except requests.exceptions.HTTPError as exc:
                        detail = ""
                        if exc.response is not None:
                            detail = exc.response.text[:180]
                        with self.lock:
                            self.status = "Roboflow request failed"
                            self.error_message = f"{exc} {detail}"[:180]

                    except Exception as exc:
                        with self.lock:
                            self.status = "Detection error"
                            self.error_message = str(exc)[:180]

            self.stop_event.wait(0.1)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        with self.lock:
            self.latest_frame = image.copy()
            self.frame_received = True
            self.frame_size = image.shape[:2]
            predictions = list(self.predictions)
            status = self.status
            error = self.error_message

        # Boxes are already mapped to this camera frame's dimensions.
        output = draw_detections(
            image,
            predictions,
            title="Live Bottles"
        )

        cv2.putText(
            output,
            status[:100],
            (15, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 255),
            2,
            cv2.LINE_AA
        )

        if error:
            cv2.putText(
                output,
                error[:100],
                (15, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 0, 255),
                1,
                cv2.LINE_AA
            )

        return av.VideoFrame.from_ndarray(output, format="bgr24")

    def on_ended(self):
        self.stop_event.set()


# =========================================================
# USER INTERFACE
# =========================================================

upload_tab, camera_tab = st.tabs([
    "📁 Upload Image",
    "📷 Live Camera"
])


# -------------------- UPLOAD IMAGE --------------------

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

            if st.button(
                "🔍 Count Bottles",
                type="primary",
                use_container_width=True
            ):
                try:
                    with st.spinner("SmartCount AI is detecting bottles..."):
                        predictions = detect_bottles(image)

                    result = draw_detections(image, predictions)

                    st.success("Detection completed!")
                    st.metric("Total Bottles Detected", len(predictions))
                    st.image(
                        cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
                        caption="SmartCount AI Result",
                        use_container_width=True
                    )

                    st.caption(
                        "This version uses one full-image inference request "
                        "and conservative duplicate filtering. It avoids "
                        "overlapping tiles that previously created false "
                        "detections on cardboard."
                    )

                except requests.exceptions.HTTPError as exc:
                    detail = ""
                    if exc.response is not None:
                        detail = exc.response.text[:500]
                    st.error(f"Roboflow HTTP error: {exc}\n{detail}")

                except Exception as exc:
                    st.error(f"Detection failed: {exc}")


# -------------------- LIVE CAMERA --------------------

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
        "Tap START and allow camera permission. "
        "Keep this page open while live counting runs."
    )

    ctx = webrtc_streamer(
        key=f"smartcount-camera-{facing_mode}",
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
            "playsInline": True,
            "controls": False
        }
    )

    if ctx.state.playing:
        st.success(
            "Camera stream is running. "
            "The AI checks a camera frame approximately every 2.5 seconds."
        )
        st.caption(
            "Look at the video overlay: it should change from waiting "
            "to Detection active after the first Roboflow response."
        )
    else:
        st.warning(
            "Tap START to connect the camera. If the camera opens but "
            "detection does not begin, check the status text on the video. "
            "The app needs an active internet connection to reach Roboflow."
        )


# -------------------- FOOTER --------------------

st.divider()
st.caption("SmartCount AI | Full Bottle Detection System")
