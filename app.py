"""
app.py
------
Flask REST API and mobile-responsive web dashboard for the
AI-Powered Traffic Flow Optimization System.

Endpoints:
    GET  /          -> Mobile-responsive intersection control & image analysis UI
    POST /simulate  -> Compute adaptive signal timings from 4-way lane counts
    POST /analyze   -> Detect vehicles from an uploaded road camera image
    GET  /health    -> API and computer vision detector status check
"""

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from traffic_optimizer import TrafficFlowOptimizer

app = Flask(__name__)
optimizer = TrafficFlowOptimizer()

HTML_DASHBOARD = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Traffic Flow Optimization System</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      margin: 0;
      padding: 16px;
    }
    .container {
      max-width: 960px;
      margin: 0 auto;
    }
    header {
      background: linear-gradient(135deg, #1e3a8a, #0284c7);
      padding: 20px;
      border-radius: 14px;
      margin-bottom: 18px;
    }
    header h1 { margin: 0; font-size: 1.35rem; }
    header p { margin: 6px 0 0; font-size: 0.88rem; opacity: 0.9; }
    .grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 16px;
    }
    @media (min-width: 720px) {
      .grid { grid-template-columns: 1fr 1fr; }
    }
    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 14px;
      padding: 18px;
    }
    .card h2 { margin-top: 0; font-size: 1.05rem; color: #38bdf8; }
    .lane-row {
      display: grid;
      grid-template-columns: 80px repeat(4, 1fr);
      gap: 6px;
      align-items: center;
      margin-bottom: 10px;
      font-size: 0.85rem;
    }
    .lane-header { font-weight: 600; color: #94a3b8; font-size: 0.75rem; text-align: center; }
    input[type="number"] {
      width: 100%;
      padding: 7px 6px;
      border-radius: 8px;
      border: 1px solid #475569;
      background: #0f172a;
      color: #f8fafc;
      text-align: center;
      font-size: 0.9rem;
    }
    button {
      width: 100%;
      padding: 11px;
      border: none;
      border-radius: 10px;
      background: #0284c7;
      color: #ffffff;
      font-weight: 600;
      font-size: 0.95rem;
      cursor: pointer;
      margin-top: 8px;
    }
    button:hover { background: #0369a1; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin-bottom: 14px;
    }
    .metric-box {
      background: #0f172a;
      padding: 10px;
      border-radius: 10px;
      text-align: center;
    }
    .metric-val { font-size: 1.15rem; font-weight: 700; color: #38bdf8; }
    .metric-lbl { font-size: 0.72rem; color: #94a3b8; margin-top: 2px; }
    .signal-card {
      background: #0f172a;
      border-radius: 10px;
      padding: 10px 12px;
      margin-bottom: 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.88rem;
    }
    .badge {
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }
    .Low { background: #14532d; color: #86efac; }
    .Moderate { background: #713f12; color: #fde047; }
    .High { background: #7c2d12; color: #fdba74; }
    .Severe { background: #7f1d1d; color: #fca5a5; }
    .green-time { font-weight: 700; color: #4ade80; font-size: 1rem; }
    .upload-box { margin-top: 16px; }
    input[type="file"] { width: 100%; margin: 8px 0; color: #cbd5e1; }
    #imageResult { margin-top: 10px; font-size: 0.88rem; color: #e2e8f0; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>AI-Powered Traffic Flow Optimization System</h1>
      <p>Computer Vision Vehicle Detection &amp; Adaptive Signal Control Dashboard</p>
    </header>

    <div class="grid">
      <div class="card">
        <h2>1. Intersection Lane Vehicle Counts</h2>
        <div class="lane-row">
          <div></div>
          <div class="lane-header">Cars</div>
          <div class="lane-header">Bikes</div>
          <div class="lane-header">Buses</div>
          <div class="lane-header">Trucks</div>
        </div>
        <div id="laneInputs"></div>
        <button onclick="runSimulation()">Optimize Signal Timings</button>

        <div class="upload-box">
          <h2>2. Road Camera Frame Detection</h2>
          <input type="file" id="roadImage" accept="image/*" />
          <button onclick="analyzeImage()">Detect Vehicles from Image</button>
          <div id="imageResult"></div>
        </div>
      </div>

      <div class="card">
        <h2>3. Live Signal Timing Output</h2>
        <div class="metrics">
          <div class="metric-box">
            <div class="metric-val" id="totalPcu">-</div>
            <div class="metric-lbl">Total PCU Load</div>
          </div>
          <div class="metric-box">
            <div class="metric-val" id="priorityLane">-</div>
            <div class="metric-lbl">Priority Lane</div>
          </div>
          <div class="metric-box">
            <div class="metric-val" id="waitSaved">-</div>
            <div class="metric-lbl">Wait Reduction</div>
          </div>
        </div>
        <div id="signalResults"></div>
      </div>
    </div>
  </div>

  <script>
    const defaultLanes = {
      North: { car: 14, motorcycle: 8, bus: 2, truck: 1 },
      South: { car: 5, motorcycle: 3, bus: 0, truck: 0 },
      East:  { car: 22, motorcycle: 10, bus: 3, truck: 2 },
      West:  { car: 3, motorcycle: 2, bus: 0, truck: 0 }
    };

    function renderInputs() {
      const container = document.getElementById("laneInputs");
      container.innerHTML = Object.entries(defaultLanes).map(([lane, c]) => `
        <div class="lane-row">
          <strong>${lane}</strong>
          <input type="number" min="0" id="${lane}_car" value="${c.car}" />
          <input type="number" min="0" id="${lane}_motorcycle" value="${c.motorcycle}" />
          <input type="number" min="0" id="${lane}_bus" value="${c.bus}" />
          <input type="number" min="0" id="${lane}_truck" value="${c.truck}" />
        </div>
      `).join("");
    }

    async function runSimulation() {
      const lanes = {};
      for (const lane of Object.keys(defaultLanes)) {
        lanes[lane] = {
          car: Number(document.getElementById(`${lane}_car`).value || 0),
          motorcycle: Number(document.getElementById(`${lane}_motorcycle`).value || 0),
          bus: Number(document.getElementById(`${lane}_bus`).value || 0),
          truck: Number(document.getElementById(`${lane}_truck`).value || 0)
        };
      }

      const res = await fetch("/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lanes })
      });
      const data = await res.json();

      document.getElementById("totalPcu").textContent = data.total_intersection_pcu;
      document.getElementById("priorityLane").textContent = data.priority_lane;
      document.getElementById("waitSaved").textContent = `${data.estimated_wait_reduction_pct}%`;

      const list = document.getElementById("signalResults");
      list.innerHTML = Object.entries(data.lanes).map(([lane, info]) => `
        <div class="signal-card">
          <div>
            <strong>${lane} Approach</strong> (${info.total_vehicles} vehicles | ${info.pcu} PCU)
            <div style="margin-top:4px;"><span class="badge ${info.density}">${info.density} Density</span></div>
          </div>
          <div class="green-time">${info.recommended_green_sec}s GREEN</div>
        </div>
      `).join("");
    }

    async function analyzeImage() {
      const fileInput = document.getElementById("roadImage");
      const out = document.getElementById("imageResult");
      if (!fileInput.files.length) {
        out.textContent = "Please select a road traffic image first.";
        return;
      }
      out.textContent = "Running vehicle detection...";
      const formData = new FormData();
      formData.append("image", fileInput.files[0]);

      const res = await fetch("/analyze", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        out.textContent = data.error || "Failed to analyze image.";
        return;
      }
      out.innerHTML = `
        <strong>Detected:</strong> Cars: ${data.counts.car}, Bikes: ${data.counts.motorcycle},
        Buses: ${data.counts.bus}, Trucks: ${data.counts.truck}<br/>
        <strong>Density:</strong> ${data.density} (${data.pcu} PCU) &rarr;
        <strong>Recommended Green Signal:</strong> ${data.recommended_green_sec}s
      `;
    }

    renderInputs();
    runSimulation();
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    """Render the mobile-responsive traffic optimization dashboard."""
    return render_template_string(HTML_DASHBOARD)


@app.route("/simulate", methods=["POST"])
def simulate():
    """Compute adaptive green signal timings for a multi-lane intersection."""
    payload = request.get_json(silent=True) or {}
    lanes = payload.get("lanes")
    if not lanes or not isinstance(lanes, dict):
        return jsonify({"error": "Provide a valid 'lanes' dictionary."}), 400

    result = optimizer.optimize_intersection(lanes)
    return jsonify(result), 200


@app.route("/analyze", methods=["POST"])
def analyze():
    """Detect vehicles from an uploaded road image and compute optimal green timing."""
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded under 'image' field."}), 400

    file_bytes = np.frombuffer(request.files["image"].read(), np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid or unreadable image file."}), 400

    counts = optimizer.detect_vehicles(frame)
    pcu, density = optimizer.calculate_pcu_and_density(counts)
    green_sec = max(15, min(75, round(15 + pcu * 1.8)))

    return jsonify({
        "detector_backend": optimizer.detector_backend,
        "counts": counts,
        "pcu": pcu,
        "density": density,
        "recommended_green_sec": green_sec,
    }), 200


@app.route("/health", methods=["GET"])
def health():
    """Health-check endpoint."""
    return jsonify({"status": "healthy", "detector_backend": optimizer.detector_backend}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
