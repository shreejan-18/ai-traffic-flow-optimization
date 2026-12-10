# AI-Powered Traffic Flow Optimization System (Major Project)

An end-to-end computer vision and intelligent signal control system that analyzes road camera frames, detects vehicles using **YOLOv8** and **OpenCV**, classifies lane congestion density, and dynamically optimizes traffic signal green-light timings.

## Features
- **Vehicle Detection & Frame Preprocessing:** Extracts video/image frames, applies resizing, Gaussian noise reduction, and brightness normalization via OpenCV, and detects vehicles (`car`, `motorcycle`, `bus`, `truck`) using Ultralytics YOLOv8 (with an automatic OpenCV contour fallback if model weights are offline).
- **Traffic Density Classification:** Categorizes real-time traffic into **Low**, **Moderate**, **High**, or **Severe** congestion levels based on weighted Passenger Car Unit (PCU) counts.
- **Dynamic Signal Control Logic:** Computes adaptive green-signal durations (15s–75s) across a 4-way intersection, reducing average wait times compared to fixed-timer signals.
- **REST API & Mobile-Responsive Dashboard:** Flask backend (`/analyze`, `/simulate`, `/health`) paired with a responsive web interface for live intersection simulation and image analysis.

## Project Structure
```text
ai-traffic-flow-optimization/
├── README.md
├── requirements.txt
├── traffic_optimizer.py
└── app.py
