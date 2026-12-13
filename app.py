"""Smart Accident Detection: Streamlit app (image + video). Run: streamlit run app.py"""
import json
import tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("models/best_model.keras")
NAMES_PATH = Path("models/class_names.json")
DANGER = ("accident", "fire")

st.set_page_config(page_title="Smart Accident Detection", page_icon="🚗")
st.title("🚗 Smart Accident Detection")
st.caption("Deep-learning classification of road scenes: accident, fire, dense or sparse traffic.")


@st.cache_resource(show_spinner="Loading model...")
def load():
    return tf.keras.models.load_model(MODEL_PATH), json.loads(NAMES_PATH.read_text(encoding="utf-8"))


if not MODEL_PATH.exists():
    st.error("models/best_model.keras not found. Train the model first (notebook sections 5-6).")
    st.stop()
model, class_names = load()
H, W = int(model.input_shape[1]), int(model.input_shape[2])


def predict(rgb):
    """Probabilities for one RGB image. The model rescales pixels itself."""
    x = tf.image.resize(tf.convert_to_tensor(rgb, dtype=tf.float32), (H, W))
    return model.predict(x[None, ...], verbose=0)[0]


class AlertTracker:
    """Smooth predictions over a window and alert only after repeated detections."""

    def __init__(self, threshold, min_consecutive, window=5):
        self.threshold, self.min_consecutive = threshold, min_consecutive
        self.history, self.streak, self.streak_label = deque(maxlen=window), 0, None

    def update(self, probs):
        self.history.append(probs)
        mean = np.mean(self.history, axis=0)
        i = int(np.argmax(mean))
        label, conf = class_names[i], float(mean[i])
        danger = label in DANGER and conf >= self.threshold
        if danger and label == self.streak_label:
            self.streak += 1
        elif danger:
            self.streak, self.streak_label = 1, label
        else:
            self.streak, self.streak_label = 0, None
        return label, conf, self.streak >= self.min_consecutive, mean


def sample_frames(path, every_sec):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Cannot open this video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, i = max(1, int(round(fps * every_sec))), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


with st.sidebar:
    st.header("Alert settings")
    threshold = st.slider("Confidence threshold", 0.3, 0.95, 0.6, 0.05)
    every_sec = st.slider("Video: analyse a frame every (s)", 0.5, 5.0, 1.0, 0.5)
    min_consecutive = st.slider("Video: detections in a row to alert", 1, 6, 3)

tab_img, tab_vid = st.tabs(["📷 Image", "🎞️ Video"])

with tab_img:
    up = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"], key="img")
    if up:
        img = Image.open(up)
        st.image(img, caption="Uploaded image", use_container_width=True)
        probs = predict(np.asarray(img.convert("RGB")))
        i = int(np.argmax(probs))
        label, conf = class_names[i], float(probs[i])
        if label in DANGER and conf < threshold:
            st.warning(f"Possible {label} but low confidence ({conf:.1%}). Please review manually.")
        elif label == "accident":
            st.error(f"⚠️ Accident detected ({conf:.1%} confidence)")
        elif label == "fire":
            st.error(f"🔥 Fire detected ({conf:.1%} confidence)")
        else:
            st.success(f"✅ No accident or fire: {label.replace('_', ' ')} ({conf:.1%})")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=class_names))

with tab_vid:
    vid = st.file_uploader("Upload a traffic video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    if vid:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid.name).suffix) as tmp:
            tmp.write(vid.read())
        tracker, rows, first_alert = AlertTracker(threshold, min_consecutive), [], None
        bar = st.progress(0.0, text="Analysing video...")
        try:
            for k, (t, frame) in enumerate(sample_frames(tmp.name, every_sec)):
                label, conf, alert, mean = tracker.update(predict(frame))
                rows.append({"time (s)": round(t, 1), **dict(zip(class_names, mean))})
                if alert and first_alert is None:
                    first_alert = (t, label, conf, frame)
                bar.progress(min(0.99, (k + 1) / 60), text=f"Analysed {k + 1} frames")
        except ValueError as e:
            st.error(str(e))
        bar.empty()
        if rows:
            if first_alert:
                t, label, conf, frame = first_alert
                st.error(f"🚨 {label.upper()} alert at {t:.1f}s (smoothed confidence {conf:.1%})")
                st.image(frame, caption=f"Frame at {t:.1f}s", use_container_width=True)
            else:
                st.success("✅ No sustained accident or fire detected in this video.")
            st.line_chart(pd.DataFrame(rows).set_index("time (s)"))
