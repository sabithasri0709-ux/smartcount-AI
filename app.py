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

        duplicate = any(
            calculate_iou(candidate, kept) > 0.70
            for kept in final_predictions
        )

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
    output = image.copy()

    for pred in predictions:
        confidence = pred.get("confidence", 0)

        if confidence < 0.30:
            continue

        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["width"])
        h = int(pred["height"])

        x1 = int(x - w / 2)
        y1 = int(y - h / 2)
        x2 = int(x + w / 2)
        y2 = int(y + h / 2)

        # Bright, thick green bounding box
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        # High-contrast confidence label
        label = f"Bottle {confidence:.2f}"

        cv2.rectangle(
            output,
            (x1, max(0, y1 - 30)),
            (x1 + 150, y1),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            output,
            label,
            (x1 + 4, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

    return output
