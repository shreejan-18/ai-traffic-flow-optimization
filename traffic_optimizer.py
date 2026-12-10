"""
traffic_optimizer.py
--------------------
Core computer vision and adaptive signal control engine for the
AI-Powered Traffic Flow Optimization System.

Pipeline:
    1. Extract & preprocess road camera frames (resize, denoise, normalize).
    2. Detect vehicles using YOLOv8 (with OpenCV morphological fallback).
    3. Compute Passenger Car Unit (PCU) load and classify traffic density.
    4. Calculate dynamic green-signal timings and evaluate wait-time savings.
"""

from typing import Any
import cv2
import numpy as np

# COCO dataset class IDs corresponding to road vehicles
VEHICLE_CLASS_MAP = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Passenger Car Unit (PCU) weights reflecting road space occupancy
PCU_WEIGHTS = {
    "motorcycle": 0.5,
    "car": 1.0,
    "bus": 2.5,
    "truck": 3.0,
}

# Signal timing bounds (in seconds)
MIN_GREEN_TIME = 15
MAX_GREEN_TIME = 75
FIXED_TIMER_BASELINE = 40


class TrafficFlowOptimizer:
    """Handles frame preprocessing, vehicle detection, and signal timing optimization."""

    def __init__(self, model_weights: str = "yolov8n.pt") -> None:
        """
        Initialize the vehicle detector. Falls back gracefully to OpenCV
        contour detection if YOLO weights cannot be downloaded in offline environments.
        """
        self.detector_backend = "opencv-fallback"
        self.model = None
        try:
            from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

            self.model = YOLO(model_weights)
            self.detector_backend = "yolov8"
        except Exception:
            self.model = None

    @staticmethod
    def preprocess_frame(frame: np.ndarray, target_size: tuple[int, int] = (640, 480)) -> np.ndarray:
        """
        Resize frame, reduce sensor noise, and normalize lighting contrast.

        Args:
            frame (np.ndarray): Raw BGR image array from road camera.
            target_size (tuple[int, int]): Standard (width, height) dimensions.

        Returns:
            np.ndarray: Preprocessed BGR frame ready for detection.
        """
        resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        denoised = cv2.GaussianBlur(resized, (3, 3), 0)

        # Normalize luminance channel (Y in YCrCb) using CLAHE for varying daylight
        ycrcb = cv2.cvtColor(denoised, cv2.COLOR_BGR2YCrCb)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        normalized = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        return normalized

    def detect_vehicles(self, frame: np.ndarray) -> dict[str, int]:
        """
        Detect and count vehicles by category in a preprocessed frame.

        Args:
            frame (np.ndarray): Preprocessed BGR image.

        Returns:
            dict[str, int]: Vehicle counts per class ('car', 'motorcycle', 'bus', 'truck').
        """
        counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        processed = self.preprocess_frame(frame)

        if self.model is not None:
            results = self.model.predict(processed, conf=0.35, verbose=False)
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id in VEHICLE_CLASS_MAP:
                    counts[VEHICLE_CLASS_MAP[cls_id]] += 1
            return counts

        # Fallback: edge + contour area estimation when running without YOLO weights
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 500 <= area < 1800:
                counts["motorcycle"] += 1
            elif 1800 <= area < 7500:
                counts["car"] += 1
            elif 7500 <= area < 15000:
                counts["bus"] += 1
            elif area >= 15000:
                counts["truck"] += 1

        return counts

    @staticmethod
    def calculate_pcu_and_density(counts: dict[str, int]) -> tuple[float, str]:
        """
        Compute weighted Passenger Car Units (PCU) and classify congestion level.

        Args:
            counts (dict[str, int]): Vehicle counts by category.

        Returns:
            tuple[float, str]: (pcu_score, density_label)
        """
        pcu = sum(counts.get(v_type, 0) * weight for v_type, weight in PCU_WEIGHTS.items())
        pcu = round(pcu, 1)

        if pcu <= 8:
            density = "Low"
        elif pcu <= 18:
            density = "Moderate"
        elif pcu <= 30:
            density = "High"
        else:
            density = "Severe"

        return pcu, density

    def optimize_intersection(self, lanes_data: dict[str, dict[str, int]]) -> dict[str, Any]:
        """
        Compute proportional green-light durations across all intersection lanes
        and evaluate traffic flow improvement against a fixed 40s signal cycle.

        Args:
            lanes_data (dict[str, dict[str, int]]): Mapping of lane name -> vehicle counts.

        Returns:
            dict[str, Any]: Per-lane timings, density classifications, and efficiency metrics.
        """
        lane_summaries = {}
        total_pcu = 0.0

        for lane, counts in lanes_data.items():
            pcu, density = self.calculate_pcu_and_density(counts)
            total_pcu += pcu
            lane_summaries[lane] = {
                "counts": counts,
                "total_vehicles": sum(counts.values()),
                "pcu": pcu,
                "density": density,
            }

        # Allocate green times proportionally within [MIN_GREEN_TIME, MAX_GREEN_TIME]
        cycle_budget = len(lanes_data) * FIXED_TIMER_BASELINE
        for lane, info in lane_summaries.items():
            if total_pcu == 0:
                green_sec = MIN_GREEN_TIME
            else:
                share = info["pcu"] / total_pcu
                raw_sec = round(share * cycle_budget)
                green_sec = max(MIN_GREEN_TIME, min(MAX_GREEN_TIME, raw_sec))
            info["recommended_green_sec"] = green_sec

        # Estimate wait-time reduction compared to static fixed-timer scheduling
        fixed_wait = sum(info["pcu"] * FIXED_TIMER_BASELINE for info in lane_summaries.values())
        adaptive_wait = sum(
            info["pcu"] * max(10, (cycle_budget - info["recommended_green_sec"]) * 0.65)
            for info in lane_summaries.values()
        )
        reduction_pct = (
            round(max(0.0, ((fixed_wait - adaptive_wait) / fixed_wait) * 100), 1)
            if fixed_wait > 0
            else 0.0
        )

        # Recommend priority lane (highest PCU load)
        priority_lane = max(lane_summaries, key=lambda k: lane_summaries[k]["pcu"])

        return {
            "detector_backend": self.detector_backend,
            "total_intersection_pcu": round(total_pcu, 1),
            "priority_lane": priority_lane,
            "estimated_wait_reduction_pct": reduction_pct,
            "lanes": lane_summaries,
        }
