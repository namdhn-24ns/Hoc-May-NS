import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from test_real_time import save_hard_sample
from waste_detector import BASE_DIR, CLASS_META, Detection, WasteDetector, sample_image_dir


HTML_PAGE = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>YOLOv8 Waste Detection — Upgraded Studio</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel2: #1e293b;
    --border: #293548;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 24px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 18px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 12px; padding: 3px 9px; border-radius: 999px; background: rgba(56,189,248,.15); color: var(--accent); border: 1px solid rgba(56,189,248,.35); }
  .layout { display: grid; grid-template-columns: 1fr 360px; gap: 18px; padding: 18px 24px; max-width: 1440px; margin: 0 auto; }
  @media (max-width: 980px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
  .tab {
    background: var(--panel2); color: var(--muted); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
  }
  .tab.active { background: rgba(56,189,248,.18); color: var(--accent); border-color: var(--accent); }
  .viewport {
    position: relative; background: #020617; border-radius: 10px; overflow: hidden;
    border: 1px solid var(--border); min-height: 420px; display: flex; align-items: center; justify-content: center;
  }
  .viewport img, .viewport video { max-width: 100%; max-height: 600px; display: block; object-fit: contain; }
  .placeholder { color: var(--muted); text-align: center; padding: 32px; font-size: 14px; }
  .toolbar { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; align-items: center; }
  button.btn {
    background: var(--accent); color: #082f49; border: none; padding: 9px 15px;
    border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 13px;
  }
  button.btn.secondary { background: var(--panel2); color: var(--text); border: 1px solid var(--border); }
  button.btn.danger { background: rgba(239,68,68,.2); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); }
  button.btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .ctrl-group { margin-bottom: 14px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
  .ctrl-group:last-child { border-bottom: none; margin-bottom: 0; }
  .ctrl-label { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
  select, input[type=range] { width: 100%; }
  select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 8px 10px; border-radius: 8px; font-size: 13px;
  }
  .toggle {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 0; font-size: 13px; cursor: pointer;
  }
  .toggle small { display: block; color: var(--muted); font-size: 11px; }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
  .metric { background: var(--panel2); border-radius: 8px; padding: 10px; text-align: center; border: 1px solid var(--border); }
  .metric .v { font-size: 18px; font-weight: 800; color: var(--accent); }
  .metric .k { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .det-list { display: flex; flex-direction: column; gap: 8px; max-height: 280px; overflow-y: auto; }
  .det-item {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel2); border-left: 4px solid var(--accent);
    padding: 9px 12px; border-radius: 8px; font-size: 13px;
  }
  .det-item .sub { font-size: 11px; color: var(--muted); }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 700; }
  .samples { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .sample-chip {
    font-size: 11px; background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 4px 8px; border-radius: 6px; cursor: pointer;
  }
  .sample-chip:hover { border-color: var(--accent); }
  .status-msg { font-size: 12px; color: var(--muted); margin-left: auto; }
</style>
</head>
<body>
<header>
  <h1>♻️ Waste Detection &amp; Classification <span class="badge">Upgraded Engine v2</span></h1>
  <div style="font-size:12px;color:var(--muted)" id="deviceBadge">Đang kết nối...</div>
</header>

<div class="layout">
  <div class="card">
    <div class="tabs">
      <button class="tab active" data-tab="server">📷 Camera Trực Tiếp (Server)</button>
      <button class="tab" data-tab="browser">🌐 Camera Trình Duyệt</button>
      <button class="tab" data-tab="upload">🖼️ Kiểm Thử Ảnh</button>
    </div>

    <div id="pane-server">
      <div class="viewport">
        <img id="mjpegStream" style="display:none" alt="Live stream">
        <div class="placeholder" id="serverPlaceholder">
          Nhấn <b>Bật Camera</b> để xem luồng nhận diện real-time trực tiếp trên trình duyệt.<br>
          <small>Hệ thống dùng Agnostic NMS + Ngưỡng hiệu chỉnh + Crop-Verify + Temporal Smoothing.</small>
        </div>
      </div>
      <div class="toolbar">
        <button class="btn" id="btnStartCam">▶ Bật Camera</button>
        <button class="btn danger" id="btnStopCam" disabled>⏹ Tắt Camera</button>
        <button class="btn secondary" id="btnCapture" disabled>💾 Lưu mẫu khó (Hard Sample)</button>
        <span class="status-msg" id="serverStatus">Sẵn sàng</span>
      </div>
    </div>

    <div id="pane-browser" style="display:none">
      <div class="viewport">
        <video id="browserVideo" autoplay playsinline muted style="display:none"></video>
        <img id="browserAnnotated" style="display:none" alt="Browser detection">
        <div class="placeholder" id="browserPlaceholder">
          Dùng webcam qua trình duyệt (<code>getUserMedia</code>) và gửi khung hình về mô hình Python.
        </div>
      </div>
      <div class="toolbar">
        <button class="btn" id="btnStartBrowser">▶ Bật Webcam Trình Duyệt</button>
        <button class="btn danger" id="btnStopBrowser" disabled>⏹ Dừng</button>
        <span class="status-msg" id="browserStatus">Chưa bật</span>
      </div>
    </div>

    <div id="pane-upload" style="display:none">
      <div class="viewport">
        <img id="uploadPreview" style="display:none" alt="Prediction preview">
        <div class="placeholder" id="uploadPlaceholder">
          Chọn ảnh rác thải từ máy tính hoặc thử nhanh các ảnh từ tập test bên dưới.
        </div>
      </div>
      <div class="toolbar">
        <input type="file" id="fileInput" accept="image/*">
        <span class="status-msg" id="uploadStatus"></span>
      </div>
      <div style="margin-top:10px;font-size:12px;color:var(--muted)">Thử nhanh ảnh từ tập test:</div>
      <div class="samples" id="sampleList"></div>
    </div>
  </div>

  <div class="card">
    <div class="metrics">
      <div class="metric"><div class="v" id="mFps">0.0</div><div class="k">FPS</div></div>
      <div class="metric"><div class="v" id="mMs">0 ms</div><div class="k">Độ trễ</div></div>
      <div class="metric"><div class="v" id="mCount">0</div><div class="k">Đối tượng</div></div>
    </div>

    <div class="ctrl-group">
      <div class="ctrl-label"><span>Mô hình trọng số</span></div>
      <select id="modelSelect"></select>
    </div>

    <div class="ctrl-group">
      <div class="ctrl-label"><span>Ngưỡng tin cậy (Confidence)</span><span id="confVal">0.48</span></div>
      <input type="range" id="confSlider" min="0.20" max="0.85" step="0.01" value="0.48">
    </div>

    <div class="ctrl-group">
      <label class="toggle">
        <span>Ngưỡng hiệu chỉnh từng lớp<small>Giảm nhận diện nhầm nền ở banana/orange-peel</small></span>
        <input type="checkbox" id="chkCalibrated" checked>
      </label>
      <label class="toggle">
        <span>Làm mượt theo thời gian (Tracking)<small>Chống nhấp nháy khung &amp; nhảy nhãn 1 frame</small></span>
        <input type="checkbox" id="chkSmoothing" checked>
      </label>
      <label class="toggle">
        <span>Xác minh phóng to (Crop-Verify)<small>Zoom vùng mờ/nhỏ để phân biệt nhựa/thủy tinh/xốp</small></span>
        <input type="checkbox" id="chkVerify" checked>
      </label>
      <label class="toggle">
        <span>Vùng tập trung giữa khung (ROI Zone)<small>Tăng độ nhạy khi giơ vật thể ở trung tâm camera</small></span>
        <input type="checkbox" id="chkRoi">
      </label>
      <label class="toggle">
        <span>Tăng sáng/tương phản (CLAHE)<small>Hỗ trợ camera thiếu sáng hoặc ngược sáng</small></span>
        <input type="checkbox" id="chkClahe">
      </label>
    </div>

    <div>
      <div class="ctrl-label"><span>Kết quả nhận diện &amp; Phân loại thùng rác</span></div>
      <div class="det-list" id="detList">
        <div style="color:var(--muted);font-size:13px">Chưa phát hiện vật thể nào.</div>
      </div>
    </div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let activeTab = 'server';
let pollTimer = null;
let browserStream = null;
let browserLoop = false;

document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeTab = btn.dataset.tab;
    ['server', 'browser', 'upload'].forEach(t => {
      $('pane-' + t).style.display = (t === activeTab) ? 'block' : 'none';
    });
  };
});

async function loadInitialState() {
  const res = await fetch('/api/state');
  const data = await res.json();
  $('deviceBadge').textContent = `Model: ${data.config.model} | Device: ${data.device.toUpperCase()}`;
  const sel = $('modelSelect');
  sel.innerHTML = '';
  data.models.forEach(m => {
    const opt = document.createElement('option');
    opt.value = m; opt.textContent = m + (m === 'best.pt' ? ' (Khuyên dùng - mAP50 89.4%)' : '');
    if (m === data.config.model) opt.selected = true;
    sel.appendChild(opt);
  });
  $('confSlider').value = data.config.conf;
  $('confVal').textContent = Number(data.config.conf).toFixed(2);
  $('chkCalibrated').checked = data.config.use_calibrated;
  $('chkSmoothing').checked = data.config.use_smoothing;
  $('chkVerify').checked = data.config.use_crop_verify;
  $('chkRoi').checked = data.config.use_roi;
  $('chkClahe').checked = data.config.use_clahe;

  const sl = $('sampleList');
  sl.innerHTML = '';
  (data.samples || []).forEach(name => {
    const b = document.createElement('button');
    b.className = 'sample-chip';
    b.textContent = name.slice(0, 26);
    b.onclick = () => testSample(name);
    sl.appendChild(b);
  });
}

async function pushConfig() {
  const payload = {
    model: $('modelSelect').value,
    conf: parseFloat($('confSlider').value),
    use_calibrated: $('chkCalibrated').checked,
    use_smoothing: $('chkSmoothing').checked,
    use_crop_verify: $('chkVerify').checked,
    use_roi: $('chkRoi').checked,
    use_clahe: $('chkClahe').checked,
  };
  $('confVal').textContent = payload.conf.toFixed(2);
  const res = await fetch('/api/config', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  $('deviceBadge').textContent = `Model: ${data.config.model} | Device: ${data.device.toUpperCase()}`;
}

['modelSelect', 'confSlider', 'chkCalibrated', 'chkSmoothing', 'chkVerify', 'chkRoi', 'chkClahe']
  .forEach(id => $(id).addEventListener('change', pushConfig));
$('confSlider').addEventListener('input', () => { $('confVal').textContent = Number($('confSlider').value).toFixed(2); });

function renderDetections(dets, fps, ms) {
  $('mFps').textContent = Number(fps || 0).toFixed(1);
  $('mMs').textContent = Math.round(ms || 0) + ' ms';
  $('mCount').textContent = dets.length;
  const list = $('detList');
  if (!dets.length) {
    list.innerHTML = '<div style="color:var(--muted);font-size:13px">Không phát hiện rác thải (đang lọc nhiễu nền).</div>';
    return;
  }
  list.innerHTML = dets.map(d => `
    <div class="det-item" style="border-left-color:${d.hex}">
      <div>
        <strong>${d.vi}</strong> <span style="color:var(--muted)">(${d.class_name})</span>
        <div class="sub">Phân loại: ${d.group}${d.verified ? ' • Đã xác minh Zoom' : ''}</div>
      </div>
      <span class="pill" style="background:${d.hex}22;color:${d.hex}">${Math.round(d.conf * 100)}%</span>
    </div>
  `).join('');
}

$('btnStartCam').onclick = () => {
  $('serverPlaceholder').style.display = 'none';
  $('mjpegStream').style.display = 'block';
  $('mjpegStream').src = '/video_feed?t=' + Date.now();
  $('btnStartCam').disabled = true;
  $('btnStopCam').disabled = false;
  $('btnCapture').disabled = false;
  $('serverStatus').textContent = 'Đang phát trực tiếp từ camera...';
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const r = await fetch('/api/state');
      const d = await r.json();
      renderDetections(d.detections || [], d.fps, d.stats?.inference_ms);
    } catch {}
  }, 400);
};

function resetCameraUi(message) {
  $('mjpegStream').removeAttribute('src');
  $('mjpegStream').style.display = 'none';
  $('serverPlaceholder').style.display = 'block';
  $('btnStartCam').disabled = false;
  $('btnStopCam').disabled = true;
  $('btnCapture').disabled = true;
  $('serverStatus').textContent = message;
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

$('mjpegStream').onerror = () => {
  if ($('mjpegStream').hasAttribute('src')) resetCameraUi('Không mở được camera. Kiểm tra webcam rồi thử lại.');
};

$('btnStopCam').onclick = async () => {
  await fetch('/api/camera/stop', {method: 'POST'});
  resetCameraUi('Đã tắt camera');
};

$('btnCapture').onclick = async () => {
  const r = await fetch('/api/capture', {method: 'POST'});
  const d = await r.json();
  $('serverStatus').textContent = d.ok ? ('Đã lưu: ' + d.path) : ('Lỗi: ' + d.error);
};

async function predictImageBase64(dataUrl, isStream) {
  const r = await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image: dataUrl, stream: isStream})
  });
  return await r.json();
}

$('fileInput').onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    $('uploadStatus').textContent = 'Đang phân tích...';
    const data = await predictImageBase64(reader.result, false);
    if (data.ok) {
      $('uploadPlaceholder').style.display = 'none';
      $('uploadPreview').style.display = 'block';
      $('uploadPreview').src = data.annotated;
      renderDetections(data.detections, 0, data.stats.inference_ms);
      $('uploadStatus').textContent = 'Hoàn tất (' + data.stats.inference_ms + ' ms)';
    } else {
      $('uploadStatus').textContent = 'Lỗi: ' + data.error;
    }
  };
  reader.readAsDataURL(file);
};

async function testSample(name) {
  $('uploadStatus').textContent = 'Đang chạy mẫu test...';
  const r = await fetch('/api/sample?name=' + encodeURIComponent(name));
  const data = await r.json();
  if (data.ok) {
    $('uploadPlaceholder').style.display = 'none';
    $('uploadPreview').style.display = 'block';
    $('uploadPreview').src = data.annotated;
    renderDetections(data.detections, 0, data.stats.inference_ms);
    $('uploadStatus').textContent = name + ' (' + data.stats.inference_ms + ' ms)';
  }
}

$('btnStartBrowser').onclick = async () => {
  try {
    browserStream = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}});
    const vid = $('browserVideo');
    vid.srcObject = browserStream;
    await vid.play();
    $('browserPlaceholder').style.display = 'none';
    $('browserAnnotated').style.display = 'block';
    $('btnStartBrowser').disabled = true;
    $('btnStopBrowser').disabled = false;
    $('browserStatus').textContent = 'Đang chạy...';
    browserLoop = true;
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const step = async () => {
      if (!browserLoop) return;
      if (vid.videoWidth > 0) {
        canvas.width = vid.videoWidth; canvas.height = vid.videoHeight;
        ctx.drawImage(vid, 0, 0);
        const t0 = performance.now();
        const data = await predictImageBase64(canvas.toDataURL('image/jpeg', 0.8), true);
        if (data.ok && browserLoop) {
          $('browserAnnotated').src = data.annotated;
          const fps = 1000 / Math.max(1, performance.now() - t0);
          renderDetections(data.detections, fps, data.stats.inference_ms);
        }
      }
      if (browserLoop) setTimeout(step, 30);
    };
    step();
  } catch (err) {
    $('browserStatus').textContent = 'Không mở được webcam trình duyệt: ' + err.message;
  }
};

$('btnStopBrowser').onclick = () => {
  browserLoop = false;
  if (browserStream) { browserStream.getTracks().forEach(t => t.stop()); browserStream = null; }
  $('browserAnnotated').style.display = 'none';
  $('browserPlaceholder').style.display = 'block';
  $('btnStartBrowser').disabled = false;
  $('btnStopBrowser').disabled = true;
  $('browserStatus').textContent = 'Đã dừng';
};

loadInitialState();
</script>
</body>
</html>
"""


def serialize_detections(dets: List[Detection]) -> List[dict]:
    out = []
    for d in dets:
        meta = CLASS_META.get(d.class_name, {})
        out.append({
            "class_name": d.class_name,
            "vi": meta.get("vi", d.class_name),
            "group": meta.get("group", "Khác"),
            "hex": meta.get("hex", "#38bdf8"),
            "conf": round(float(d.conf), 4),
            "verified": bool(d.verified),
            "box": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)],
        })
    return out


class AppState:
    def __init__(self, initial_model: str = "best.pt"):
        self.lock = threading.Lock()
        self.detector = WasteDetector(model_path=initial_model)
        self.config: Dict[str, object] = {
            "model": initial_model,
            "conf": 0.48,
            "use_calibrated": True,
            "use_smoothing": True,
            "use_crop_verify": True,
            "use_roi": False,
            "use_clahe": False,
        }
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_detections: List[Detection] = []
        self.latest_stats: dict = {"inference_ms": 0.0, "raw_count": 0, "final_count": 0}
        self.fps: float = 0.0
        self.cam_active = False
        self.cam_lock = threading.Lock()
        self.cap: Optional[cv2.VideoCapture] = None
        self.stream_clients = 0

    def available_models(self) -> List[str]:
        candidates = ["best.pt", "new_improve/best.pt", "tinh_chinh/best.pt"]
        return [c for c in candidates if (BASE_DIR / c).exists()]

    def sample_images(self, limit: int = 8) -> List[str]:
        d = sample_image_dir()
        if not d.exists():
            return []
        files = sorted(p.name for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        step = max(1, len(files) // limit)
        return files[::step][:limit]

    def open_camera(self, index: int = 0) -> bool:
        with self.cam_lock:
            if self.cap is not None and self.cap.isOpened():
                self.cam_active = True
                return True
            cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                cap.release()
                self.cam_active = False
                return False
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap = cap
            self.cam_active = True
            return True

    def stop_camera(self) -> None:
        with self.cam_lock:
            self.cam_active = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def read_and_infer(self) -> Optional[bytes]:
        with self.cam_lock:
            if not self.cam_active or self.cap is None:
                return None
            ok, frame = self.cap.read()
        if not ok or frame is None:
            return None

        t0 = time.perf_counter()
        with self.lock:
            cfg = dict(self.config)
            dets, stats = self.detector.detect(
                frame,
                conf=float(cfg["conf"]),
                use_calibrated=bool(cfg["use_calibrated"]),
                use_clahe=bool(cfg["use_clahe"]),
                use_roi=bool(cfg["use_roi"]),
                use_crop_verify=bool(cfg["use_crop_verify"]),
                use_smoothing=bool(cfg["use_smoothing"]),
            )
            annotated = self.detector.annotate(
                frame, dets, show_roi=bool(cfg["use_roi"]), stats=stats, fps=self.fps
            )
            dt = max(1e-4, time.perf_counter() - t0)
            inst_fps = 1.0 / dt
            self.fps = inst_fps if self.fps == 0.0 else 0.85 * self.fps + 0.15 * inst_fps
            self.latest_frame = frame
            self.latest_detections = dets
            self.latest_stats = stats

        ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return buf.tobytes() if ok_enc else None


STATE: Optional[AppState] = None


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/state":
            with STATE.lock:
                payload = {
                    "ok": True,
                    "device": STATE.detector.device,
                    "config": dict(STATE.config),
                    "models": STATE.available_models(),
                    "samples": STATE.sample_images(),
                    "detections": serialize_detections(STATE.latest_detections),
                    "stats": dict(STATE.latest_stats),
                    "fps": round(STATE.fps, 1),
                    "cam_active": STATE.cam_active,
                }
            self._send_json(payload)
            return

        if parsed.path == "/api/sample":
            qs = parse_qs(parsed.query)
            name = Path(qs.get("name", [""])[0]).name
            img_path = sample_image_dir() / name
            if not img_path.exists():
                self._send_json({"ok": False, "error": "Sample not found"}, status=404)
                return
            frame = cv2.imread(str(img_path))
            with STATE.lock:
                cfg = dict(STATE.config)
                dets, stats = STATE.detector.detect(
                    frame,
                    conf=float(cfg["conf"]),
                    use_calibrated=bool(cfg["use_calibrated"]),
                    use_clahe=bool(cfg["use_clahe"]),
                    use_roi=bool(cfg["use_roi"]),
                    use_crop_verify=bool(cfg["use_crop_verify"]),
                    use_smoothing=False,
                )
                annotated = STATE.detector.annotate(frame, dets, show_roi=bool(cfg["use_roi"]), stats=stats)
            _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            self._send_json({"ok": True, "annotated": b64, "detections": serialize_detections(dets), "stats": stats})
            return

        if parsed.path == "/video_feed":
            if not STATE.open_camera(0):
                self._send_json({"ok": False, "error": "Camera 0 not available"}, status=503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with STATE.lock:
                STATE.stream_clients += 1
            try:
                while STATE.cam_active:
                    jpg = STATE.read_and_infer()
                    if jpg is None:
                        time.sleep(0.03)
                        continue
                    part = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                    self.wfile.write(part)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            finally:
                with STATE.lock:
                    STATE.stream_clients = max(0, STATE.stream_clients - 1)
                    remaining = STATE.stream_clients
                if remaining == 0:
                    STATE.stop_camera()
            return

        self._send_json({"ok": False, "error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/config":
            data = self._read_json()
            with STATE.lock:
                if "model" in data and data["model"] != STATE.config["model"]:
                    STATE.detector.switch_model(str(data["model"]))
                    STATE.config["model"] = str(data["model"])
                for key in ("conf", "use_calibrated", "use_smoothing", "use_crop_verify", "use_roi", "use_clahe"):
                    if key in data:
                        STATE.config[key] = data[key]
                if not STATE.config["use_smoothing"]:
                    STATE.detector.stabilizer.reset()
                resp = {"ok": True, "config": dict(STATE.config), "device": STATE.detector.device}
            self._send_json(resp)
            return

        if parsed.path == "/api/camera/stop":
            STATE.stop_camera()
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/capture":
            with STATE.lock:
                if STATE.latest_frame is None:
                    self._send_json({"ok": False, "error": "Chua co khung hinh camera"}, status=400)
                    return
                saved = save_hard_sample(STATE.latest_frame, STATE.latest_detections, BASE_DIR / "hard_samples")
            self._send_json({"ok": True, "path": str(saved.relative_to(BASE_DIR))})
            return

        if parsed.path == "/api/predict":
            try:
                data = self._read_json()
                img_str = data.get("image", "")
                if "," in img_str:
                    img_str = img_str.split(",", 1)[1]
                raw_bytes = base64.b64decode(img_str)
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    self._send_json({"ok": False, "error": "Invalid image"}, status=400)
                    return
                is_stream = bool(data.get("stream", False))
                with STATE.lock:
                    cfg = dict(STATE.config)
                    dets, stats = STATE.detector.detect(
                        frame,
                        conf=float(cfg["conf"]),
                        use_calibrated=bool(cfg["use_calibrated"]),
                        use_clahe=bool(cfg["use_clahe"]),
                        use_roi=bool(cfg["use_roi"]),
                        use_crop_verify=bool(cfg["use_crop_verify"]),
                        use_smoothing=bool(cfg["use_smoothing"]) and is_stream,
                    )
                    annotated = STATE.detector.annotate(frame, dets, show_roi=bool(cfg["use_roi"]), stats=stats)
                _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
                self._send_json({
                    "ok": True,
                    "annotated": b64,
                    "detections": serialize_detections(dets),
                    "stats": stats,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        self._send_json({"ok": False, "error": "Not found"}, status=404)


def main() -> None:
    global STATE
    parser = argparse.ArgumentParser(description="Waste Detection Web Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--model", default="best.pt")
    args = parser.parse_args()

    STATE = AppState(initial_model=args.model)
    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    print(f"Waste Detection Web Studio running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STATE.stop_camera()
        server.server_close()


if __name__ == "__main__":
    main()
