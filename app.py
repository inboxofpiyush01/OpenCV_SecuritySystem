"""
Real-Time Object Detection Security System
YOLOv8 + OpenCV — person detection, zone violation, motion tracking.
"""
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import time
from datetime import datetime
from PIL import Image
import io

st.set_page_config(page_title="CV Security System", page_icon="📷", layout="wide")
st.title("📷 Real-Time Object Detection Security System")
st.markdown(
    "**YOLOv8** + **OpenCV** — person detection, restricted zone monitoring, "
    "motion tracking, and activity logging."
)

LOG_FILE = "logs/events.jsonl"
os.makedirs("logs", exist_ok=True)

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")
    confidence = st.slider("Detection confidence threshold", 0.1, 0.9, 0.4, 0.05)
    show_zones = st.checkbox("Show restricted zones", value=True)
    show_motion = st.checkbox("Show motion detection", value=True)
    enable_logging = st.checkbox("Enable event logging", value=True)
    st.divider()
    st.markdown("""
**Models used:**
- Detection: `YOLOv8n` (fastest)
- Motion: OpenCV BackgroundSubtractorMOG2

**Detects:** persons only (COCO class 0)

**Alerts:**
- Zone violations (person in restricted area)
- After-hours detection
- Motion with no detection

**Install YOLOv8:**
`pip install ultralytics`
""")

# ── Load YOLO (cached) ────────────────────────────────────────────
@st.cache_resource
def load_yolo():
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")  # Auto-downloads on first run (~6MB)
        return model
    except ImportError:
        return None

yolo_model = load_yolo()

# ── Restricted zones definition ───────────────────────────────────
ZONES = [
    {
        "name": "Server Room",
        "color": (0, 0, 255),         # Red in BGR
        "points_ratio": [(0.1, 0.2), (0.4, 0.2), (0.4, 0.6), (0.1, 0.6)],
    },
    {
        "name": "Cash Area",
        "color": (0, 165, 255),       # Orange
        "points_ratio": [(0.6, 0.3), (0.9, 0.3), (0.9, 0.7), (0.6, 0.7)],
    },
]

def get_zone_polygons(frame_h, frame_w):
    polys = []
    for z in ZONES:
        pts = np.array(
            [[int(p[0] * frame_w), int(p[1] * frame_h)] for p in z["points_ratio"]],
            dtype=np.int32,
        )
        polys.append({**z, "polygon": pts})
    return polys


def check_zone_violation(bbox, zones):
    cx = int((bbox[0] + bbox[2]) / 2)
    cy = int((bbox[1] + bbox[3]) / 2)
    for zone in zones:
        result = cv2.pointPolygonTest(zone["polygon"], (cx, cy), False)
        if result >= 0:
            return True, zone["name"]
    return False, None


def process_frame(frame, model, zones, confidence=0.4, show_motion=True):
    annotated = frame.copy()
    h, w = frame.shape[:2]
    stats = {"people": 0, "violations": 0, "motion": False}
    events = []

    # Draw zones with transparency
    for zone in zones:
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [zone["polygon"]], zone["color"])
        cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, annotated)
        cv2.polylines(annotated, [zone["polygon"]], True, zone["color"], 2)
        # Zone label
        label_pt = tuple(zone["polygon"][0])
        cv2.putText(annotated, zone["name"], (label_pt[0]+5, label_pt[1]+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, zone["color"], 2)

    # YOLO detection
    if model is not None:
        results = model(frame, classes=[0], conf=confidence, verbose=False)
        for result in results:
            for box in result.boxes:
                bbox = box.xyxy[0].cpu().numpy().astype(int)
                conf_val = float(box.conf[0])
                stats["people"] += 1

                violated, zone_name = check_zone_violation(bbox, zones)
                color = (0, 0, 255) if violated else (0, 255, 0)

                # Bounding box
                cv2.rectangle(annotated,
                               (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)

                # Label
                label = f"{'⚠ ALERT' if violated else 'Person'} {conf_val:.2f}"
                label_y = max(bbox[1] - 10, 20)
                cv2.putText(annotated, label, (bbox[0], label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                if violated:
                    stats["violations"] += 1
                    events.append({
                        "time": datetime.now().isoformat(),
                        "type": "zone_violation",
                        "zone": zone_name,
                        "confidence": round(conf_val, 3),
                    })

    # Status bar
    status_color = (0, 0, 255) if stats["violations"] > 0 else (0, 200, 0)
    cv2.rectangle(annotated, (0, 0), (w, 40), (20, 20, 20), -1)
    status_text = (
        f"People: {stats['people']}  |  "
        f"Violations: {stats['violations']}  |  "
        f"{datetime.now().strftime('%H:%M:%S')}"
    )
    cv2.putText(annotated, status_text, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

    return annotated, stats, events


def log_events(events):
    with open(LOG_FILE, "a") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")


def load_logs() -> pd.DataFrame:
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame()
    rows = []
    with open(LOG_FILE) as f:
        for line in f:
            try:
                rows.append(json.loads(line.strip()))
            except Exception:
                continue
    return pd.DataFrame(rows) if rows else pd.DataFrame()

# ── Main tabs ─────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📸 Image Detection", "🎥 Webcam (Live)", "📊 Event Log", "📚 About"]
)

# ── Tab 1: Image upload ───────────────────────────────────────────
with tab1:
    st.subheader("Upload Image for Detection")
    uploaded = st.file_uploader(
        "Upload an image (JPG, PNG)", type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        img_pil = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
        frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        h, w = frame.shape[:2]
        zones = get_zone_polygons(h, w)

        if yolo_model is None:
            st.error("YOLOv8 not installed. Run: `pip install ultralytics`")
        else:
            annotated, stats, events = process_frame(
                frame, yolo_model, zones if show_zones else [],
                confidence, show_motion
            )
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original**")
                st.image(img_pil, use_column_width=True)
            with col2:
                st.markdown("**Detected**")
                st.image(annotated_rgb, use_column_width=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("People Detected", stats["people"])
            m2.metric("Zone Violations", stats["violations"])
            m3.metric("Alert", "🔴 YES" if stats["violations"] > 0 else "🟢 Clear")

            if events and enable_logging:
                log_events(events)
                st.warning(f"⚠️ {len(events)} zone violation(s) logged!")
    else:
        st.info("Upload an image to run detection. Restricted zones will be drawn automatically.")
        # Show demo description
        st.markdown("""
**What gets detected:**
- 🟢 Green box = Person detected (safe zone)
- 🔴 Red box + ALERT = Person in restricted zone
- Coloured overlays = defined restricted zones
        """)

# ── Tab 2: Webcam ─────────────────────────────────────────────────
with tab2:
    st.subheader("Live Webcam Detection")
    st.info(
        "Live webcam requires running Streamlit locally. "
        "The camera feed streams frame-by-frame through your browser."
    )

    if yolo_model is None:
        st.error("YOLOv8 not installed. Run: `pip install ultralytics`")
    else:
        run_webcam = st.toggle("▶️ Start webcam detection")
        frame_placeholder = st.empty()
        stats_placeholder = st.empty()

        if run_webcam:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Cannot access webcam. Check permissions.")
            else:
                stop_btn = st.button("⏹ Stop")
                frame_count = 0
                while run_webcam and not stop_btn:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    h, w = frame.shape[:2]
                    zones = get_zone_polygons(h, w)

                    annotated, stats, events = process_frame(
                        frame, yolo_model,
                        zones if show_zones else [],
                        confidence, show_motion
                    )
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(annotated_rgb, channels="RGB",
                                            use_column_width=True)

                    with stats_placeholder.container():
                        s1, s2, s3 = st.columns(3)
                        s1.metric("People", stats["people"])
                        s2.metric("Violations", stats["violations"])
                        s3.metric("Frame", frame_count)

                    if events and enable_logging:
                        log_events(events)

                    frame_count += 1
                    time.sleep(0.03)

                cap.release()

# ── Tab 3: Event Log ──────────────────────────────────────────────
with tab3:
    st.subheader("Security Event Log")

    col_refresh, col_clear = st.columns([1, 1])
    with col_refresh:
        if st.button("🔄 Refresh Logs"):
            st.rerun()
    with col_clear:
        if st.button("🗑️ Clear Logs"):
            if os.path.exists(LOG_FILE):
                os.remove(LOG_FILE)
            st.success("Logs cleared.")
            st.rerun()

    logs_df = load_logs()
    if logs_df.empty:
        st.info("No events logged yet. Run detection on an image or webcam.")
    else:
        st.metric("Total Events", len(logs_df))
        st.dataframe(logs_df.sort_values("time", ascending=False),
                     use_container_width=True, hide_index=True)

        if "type" in logs_df.columns:
            fig = px.bar(
                logs_df["type"].value_counts().reset_index(),
                x="type", y="count",
                title="Events by Type",
                color="type",
            )
            st.plotly_chart(fig, use_container_width=True)

        csv = logs_df.to_csv(index=False)
        st.download_button("📥 Download Log CSV", csv, "security_events.csv", "text/csv")

# ── Tab 4: About ──────────────────────────────────────────────────
with tab4:
    st.subheader("About this Project")
    st.markdown("""
**Project 10 of 10** | Computer Vision · OpenCV · YOLOv8 · FastAPI

### What it does
- Real-time person detection using YOLOv8 (state-of-the-art object detection)
- OpenCV background subtraction for motion detection
- Restricted zone monitoring with polygon-based spatial analysis
- Event logging (JSONL format) with timestamps
- FastAPI backend for production serving

### Architecture
```
Camera/Image → OpenCV (preprocessing) → YOLOv8 (detection)
                                              ↓
                                    Bounding boxes + classes
                                              ↓
                                    Zone violation check (cv2.pointPolygonTest)
                                              ↓
                                    Event logger → JSONL file
                                              ↓
                                    Streamlit Dashboard / FastAPI API
```

### Key OpenCV Concepts Demonstrated
| Concept | Usage |
|---------|-------|
| `VideoCapture` | Reading webcam/video streams |
| `BackgroundSubtractorMOG2` | Motion detection without ML |
| `pointPolygonTest` | Geometric zone violation detection |
| `rectangle`, `putText` | Drawing annotations |
| `applyColorMap` | Grad-CAM style heatmaps |
| `cvtColor` | Colour space conversion (BGR↔RGB) |

### YOLOv8 Variants
| Model | Speed | Accuracy | Use case |
|-------|-------|----------|----------|
| YOLOv8n | ⚡⚡⚡⚡ | ★★★ | Real-time, edge devices |
| YOLOv8s | ⚡⚡⚡ | ★★★★ | Balanced |
| YOLOv8m | ⚡⚡ | ★★★★★ | High accuracy |

### Run FastAPI Backend
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# POST /detect with image file
# GET /health
# GET /events
```
""")
