"""
Real-Time Object Detection Security System
YOLOv8 + OpenCV for person detection, motion tracking, zone violation alerts.
"""
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import json
import os
import time
from collections import deque


MODEL_NAME = "yolov8n.pt"   # Nano — fastest; swap to yolov8s.pt for better accuracy
PERSON_CLASS_ID = 0
DEFAULT_CONF = 0.45
LOG_DIR = "logs"


class PersonTracker:
    """Simple centroid-based tracker to assign IDs to detected persons."""
    def __init__(self, max_disappeared=30):
        self.next_id = 0
        self.objects = {}          # id -> centroid
        self.disappeared = {}      # id -> frames missing
        self.max_disappeared = max_disappeared
        self.trails = {}           # id -> deque of centroids (for drawing trails)

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.trails[self.next_id] = deque(maxlen=30)
        self.next_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.disappeared[obj_id]
        del self.trails[obj_id]

    def update(self, centroids):
        if not centroids:
            for obj_id in list(self.disappeared):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        if not self.objects:
            for c in centroids:
                self.register(c)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            D = np.linalg.norm(
                np.array(object_centroids)[:, np.newaxis] - np.array(centroids),
                axis=2,
            )
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            used_rows, used_cols = set(), set()
            for r, c in zip(rows, cols):
                if r in used_rows or c in used_cols:
                    continue
                obj_id = object_ids[r]
                self.objects[obj_id] = centroids[c]
                self.trails[obj_id].append(centroids[c])
                self.disappeared[obj_id] = 0
                used_rows.add(r)
                used_cols.add(c)
            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols
            for r in unused_rows:
                self.disappeared[object_ids[r]] += 1
                if self.disappeared[object_ids[r]] > self.max_disappeared:
                    self.deregister(object_ids[r])
            for c in unused_cols:
                self.register(centroids[c])
        return self.objects


class SecuritySystem:
    def __init__(self, restricted_zones=None):
        print(f"[Security] Loading YOLO model: {MODEL_NAME}")
        self.model = YOLO(MODEL_NAME)
        self.tracker = PersonTracker()
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False
        )
        self.restricted_zones = restricted_zones or []
        self.event_log = []
        self.frame_count = 0
        self.total_people_seen = set()
        os.makedirs(LOG_DIR, exist_ok=True)

    def set_zones(self, zones: list):
        """Set restricted zones as list of polygon point arrays."""
        self.restricted_zones = [np.array(z, dtype=np.int32) for z in zones]

    def detect_motion(self, frame) -> bool:
        fg_mask = self.bg_subtractor.apply(frame)
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        return cv2.countNonZero(fg_mask) > 3000

    def check_zone_violation(self, cx: int, cy: int) -> bool:
        for zone in self.restricted_zones:
            if cv2.pointPolygonTest(zone, (float(cx), float(cy)), False) >= 0:
                return True
        return False

    def process_frame(self, frame: np.ndarray, conf: float = DEFAULT_CONF):
        annotated = frame.copy()
        self.frame_count += 1
        has_motion = self.detect_motion(frame)

        # Draw restricted zones
        for zone in self.restricted_zones:
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [zone], (0, 0, 255))
            cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, annotated)
            cv2.polylines(annotated, [zone], True, (0, 0, 255), 2)
            cv2.putText(annotated, "RESTRICTED", tuple(zone[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # YOLO detection
        results = self.model(frame, classes=[PERSON_CLASS_ID], conf=conf, verbose=False)
        centroids = []
        detections = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                confidence = float(box.conf[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                centroids.append((cx, cy))
                detections.append((x1, y1, x2, y2, confidence, cx, cy))

        # Update tracker
        tracked = self.tracker.update(centroids)
        self.total_people_seen.update(tracked.keys())

        violations = 0
        for (x1, y1, x2, y2, conf_score, cx, cy) in detections:
            is_violation = self.check_zone_violation(cx, cy)
            color = (0, 0, 255) if is_violation else (0, 255, 0)
            label = f"{'⚠ ALERT' if is_violation else 'Person'} {conf_score:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.circle(annotated, (cx, cy), 4, color, -1)

            if is_violation:
                violations += 1
                self._log_event("zone_violation", conf_score)

        # Draw motion indicator
        motion_color = (0, 255, 255) if has_motion else (100, 100, 100)
        cv2.putText(annotated, f"Motion: {'YES' if has_motion else 'NO'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, motion_color, 2)
        cv2.putText(annotated,
                    f"People: {len(detections)} | Alerts: {violations} | Frame: {self.frame_count}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        stats = {
            "people_count": len(detections),
            "violations": violations,
            "has_motion": has_motion,
            "frame": self.frame_count,
            "total_unique_people": len(self.total_people_seen),
        }
        return annotated, stats

    def _log_event(self, event_type: str, confidence: float):
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "confidence": round(confidence, 3),
            "frame": self.frame_count,
        }
        self.event_log.append(event)
        with open(f"{LOG_DIR}/events.jsonl", "a") as f:
            f.write(json.dumps(event) + "\n")

    def get_summary(self) -> dict:
        return {
            "total_frames": self.frame_count,
            "total_unique_people": len(self.total_people_seen),
            "total_violations": len(self.event_log),
            "events": self.event_log[-10:],
        }
