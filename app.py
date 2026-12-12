import cv2
import threading
import time
import os
import uuid
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

import main as pipeline

app = Flask(__name__)
# Allow the landing/dashboard page to call this API even if it's opened from a
# different host/IP than the one it's talking to (prevents silent "Cannot
# reach" failures caused by the browser blocking cross-origin responses).
CORS(app)

# Uploaded video files (for the "Upload Videos" landing-page mode) are capped
# at 1GB each — matches the limit shown/enforced client-side on landing.html.
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE, 'static', 'uploads')
ALLOWED_VIDEO_EXT = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

# ─── Pipeline state ───────────────────────────────────────────────────────────
_pipeline_lock    = threading.Lock()
_pipeline_started = False

# ─── MJPEG helpers ────────────────────────────────────────────────────────────
_PLACEHOLDER_CACHE = None
_PLACEHOLDER_LOCK  = threading.Lock()

def _placeholder_frame() -> bytes:
    """Thread-safe cached blank JPEG frame sent when no real frame is available."""
    global _PLACEHOLDER_CACHE
    with _PLACEHOLDER_LOCK:
        if _PLACEHOLDER_CACHE is None:
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            # Draw "NO SIGNAL" text so users know stream is waiting
            cv2.putText(blank, "NO SIGNAL", (220, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 40, 40), 2)
            cv2.putText(blank, "Press START to begin pipeline", (140, 215),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
            ok, buf = cv2.imencode('.jpg', blank, [cv2.IMWRITE_JPEG_QUALITY, 60])
            _PLACEHOLDER_CACHE = buf.tobytes() if ok else b''
    return _PLACEHOLDER_CACHE


def _encode_frame(frame: np.ndarray) -> bytes:
    """Safely encode a numpy frame to JPEG bytes."""
    try:
        frame_copy = frame.copy()   # ← critical: prevent race with writer thread
        ok, buf = cv2.imencode('.jpg', frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 78])
        return buf.tobytes() if ok else _placeholder_frame()
    except Exception:
        return _placeholder_frame()


def _mjpeg_boundary(jpeg: bytes) -> bytes:
    """Wrap JPEG bytes in an MJPEG multipart boundary with Content-Length."""
    length = str(len(jpeg)).encode()
    return (b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n'
            b'Content-Length: ' + length + b'\r\n\r\n'
            + jpeg + b'\r\n')


def _gen_stream(cam: str):
    """
    Stable MJPEG generator with:
      - frame.copy() to avoid race conditions
      - Content-Length header so browsers don't buffer frames
      - try/except around every iteration (encoding errors won't kill stream)
      - GeneratorExit handled so disconnecting clients clean up gracefully
      - keepalive: sends placeholder when pipeline hasn't started yet
    """
    target_fps = 15
    interval   = 1.0 / target_fps

    try:
        while True:
            t0 = time.monotonic()

            try:
                raw = (pipeline.latest_frame_cam1
                       if cam == "cam1"
                       else pipeline.latest_frame_cam2)

                jpeg = _encode_frame(raw) if raw is not None else _placeholder_frame()
                yield _mjpeg_boundary(jpeg)

            except Exception:
                # Encoding or pipeline error — send placeholder and keep going
                try:
                    yield _mjpeg_boundary(_placeholder_frame())
                except Exception:
                    break   # write failed → client gone

            # Precise sleep: account for encoding time
            elapsed = time.monotonic() - t0
            sleep   = max(0.0, interval - elapsed)
            if sleep > 0:
                time.sleep(sleep)

    except GeneratorExit:
        pass   # client disconnected cleanly — no traceback needed


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def landing():
    """Splash page: user enters the two DroidCam addresses before entering the dashboard."""
    return render_template('landing.html')


@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


@app.route('/stream/cam1')
def stream_cam1():
    resp = Response(
        _gen_stream('cam1'),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    resp.headers['Pragma']        = 'no-cache'
    resp.headers['Expires']       = '0'
    return resp


@app.route('/stream/cam2')
def stream_cam2():
    resp = Response(
        _gen_stream('cam2'),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    resp.headers['Pragma']        = 'no-cache'
    resp.headers['Expires']       = '0'
    return resp


@app.route('/api/stats')
def api_stats():
    """Thread-safe snapshot of all live counts from main.py."""
    with pipeline.counts_lock:
        c = dict(pipeline.live_counts)
    return jsonify({
        "cam1_active":      c.get("cam1_active",    0),
        "cam1_total":       c.get("cam1_total",     0),
        "cam2_active":      c.get("cam2_active",    0),
        "cam2_total":       c.get("cam2_total",     0),
        "matches":          c.get("matches",         0),
        "unique":           c.get("unique",          0),
        "cam1_done":        c.get("cam1_done",       False),
        "cam2_done":        c.get("cam2_done",       False),
        "cam1_status":      c.get("cam1_status",     "idle"),
        "cam2_status":      c.get("cam2_status",     "idle"),
        "cam1_error":       c.get("cam1_error",      None),
        "cam2_error":       c.get("cam2_error",      None),
        "pipeline_done":    pipeline.pipeline_done,
        "pipeline_running": pipeline.pipeline_running,
        "camera_mode":      pipeline.camera_mode,
    })


def _lan_ips():
    """Best-effort list of this machine's LAN IPs, for display on the landing page."""
    ips = set()
    try:
        import socket
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None):
            ip = info[4][0]
            if ip and not ip.startswith('127.') and ':' not in ip:
                ips.add(ip)
    except Exception:
        pass
    return sorted(ips)


@app.route('/api/ping')
def api_ping():
    """Used by landing page to verify server connectivity."""
    return jsonify({
        "ok": True,
        "status": "ABC Mall Monitoring Server",
        "lan_ips": _lan_ips(),
        "port": request.host.split(':')[-1] if ':' in request.host else "4747",
    })


@app.route('/api/test_camera', methods=['POST'])
def api_test_camera():
    """
    Reachability check for a single DroidCam URL, used by the landing page
    before starting the pipeline. Body: {"url": "http://<phone-ip>:4747/video"}
    """
    data = request.get_json(force=True, silent=True) or {}
    url  = (data.get('url') or '').strip()
    if not url:
        return jsonify({"ok": False, "message": "No camera URL provided"}), 400
    result = pipeline.test_camera_connection(url)
    return jsonify(result)


@app.route('/api/export_session', methods=['POST'])
def api_export_session():
    """
    Dump the current session's cross-camera feature stores (Re-ID + colour +
    face embeddings) to results/session_export_<timestamp>.json, for offline
    threshold-sweep / ablation evaluation via evaluation.py. Call this after
    a real recorded session, before starting a new one (reset_pipeline()
    clears the feature stores).
    """
    try:
        payload = pipeline.export_session_for_eval()
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({
        "ok": True,
        "cam1_count": len(payload["cam1_feature_store"]),
        "cam2_count": len(payload["cam2_feature_store"]),
    })


@app.errorhandler(413)
def _file_too_large(e):
    return jsonify({
        "ok": False,
        "message": "File too large — max 1GB per video"
    }), 413


@app.route('/api/upload_video', methods=['POST'])
def api_upload_video():
    """
    Accepts one video file for one camera slot from the landing page's
    "Upload Videos" mode. Saves it under static/uploads/, validates it opens
    and yields a real frame (via pipeline.test_video_file — the same style
    of check /api/test_camera does for live streams), and returns the
    server-side path to feed into /api/start as cam1_url/cam2_url. The
    pipeline treats this path exactly like a DroidCam URL — cv2.VideoCapture
    opens either one the same way.
    Form fields: 'video' (file), 'cam' ('cam1' | 'cam2')
    """
    cam = (request.form.get('cam') or '').strip()
    if cam not in ('cam1', 'cam2'):
        return jsonify({"ok": False, "message": "Missing/invalid 'cam' field (cam1 or cam2)"}), 400

    if 'video' not in request.files or not request.files['video'].filename:
        return jsonify({"ok": False, "message": "No video file uploaded (field: 'video')"}), 400

    f = request.files['video']
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_VIDEO_EXT:
        return jsonify({
            "ok": False,
            "message": f"Unsupported file type '{ext}' — use MP4, AVI, MOV, MKV, or WebM"
        }), 400

    safe_name = secure_filename(f.filename) or "video"
    saved_name = f"{cam}_{uuid.uuid4().hex[:8]}_{safe_name}"
    saved_path = os.path.join(UPLOAD_DIR, saved_name)

    try:
        f.save(saved_path)
    except Exception as e:
        return jsonify({"ok": False, "message": f"Could not save file: {e}"}), 500

    result = pipeline.test_video_file(saved_path)
    if not result.get("ok"):
        # Uploaded but unusable (corrupt / unsupported codec) — clean up.
        try:
            os.remove(saved_path)
        except OSError:
            pass
        return jsonify(result), 422

    result["path"] = saved_path
    return jsonify(result)


@app.route('/api/start', methods=['POST'])
def api_start():
    """
    Start (or restart) the detection pipeline in a background thread.
    Required JSON body: {"cam1_url": "...", "cam2_url": "..."} — the two
    video sources the client verified on the landing page, either DroidCam
    addresses (mode="live") or uploaded video file paths (mode="file").
    Both are required: there is no default camera source anywhere in this
    app, so the pipeline always connects to whatever the client provided.
    """
    global _pipeline_started
    data     = request.get_json(force=True, silent=True) or {}
    cam1_url = (data.get('cam1_url') or '').strip()
    cam2_url = (data.get('cam2_url') or '').strip()
    mode     = (data.get('mode') or '').strip() or None

    if not cam1_url or not cam2_url:
        return jsonify({
            "ok": False,
            "error": "Both cam1_url and cam2_url are required — "
                     "enter/upload and verify both cameras on the landing page first."
        }), 400

    with _pipeline_lock:
        if pipeline.pipeline_running:
            return jsonify({"ok": False, "error": "Pipeline already running"}), 409
        pipeline.set_camera_urls(cam1_url, cam2_url, mode=mode)
        pipeline.reset_pipeline()
        _pipeline_started = True

    t = threading.Thread(target=pipeline.run_pipeline, daemon=True)
    t.start()
    return jsonify({
        "ok": True,
        "message": "Pipeline started",
        "cam1_url": pipeline.cam1_url,
        "cam2_url": pipeline.cam2_url,
        "camera_mode": pipeline.camera_mode,
    })


# ─── Static file serving ──────────────────────────────────────────────────────
@app.route('/static/extracted/<path:filename>')
def serve_extracted(filename):
    return send_from_directory(os.path.join(BASE, 'static', 'extracted'), filename)


@app.route('/static/outputs/<path:filename>')
def serve_outputs(filename):
    return send_from_directory(os.path.join(BASE, 'static', 'outputs'), filename)


# ─── Search APIs (unchanged) ──────────────────────────────────────────────────
@app.route('/api/search/id/<int:gid>')
def search_by_id(gid: int):
    person = pipeline.search_by_id(gid)
    if person is None:
        return jsonify({"error": f"Person ID {gid} not found"}), 404
    return jsonify(pipeline._safe_person(person))


@app.route('/api/search/display_id/<int:did>')
def search_by_display_id(did: int):
    cam     = request.args.get('cam')
    results = pipeline.search_by_display_id(did, cam)
    return jsonify({"count": len(results),
                    "results": [pipeline._safe_person(p) for p in results]})


@app.route('/api/search/face', methods=['POST'])
def search_by_face():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded (field: 'image')"}), 400
    file_bytes = request.files['image'].read()
    nparr      = np.frombuffer(file_bytes, np.uint8)
    img        = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Cannot decode image"}), 400
    top_k   = int(request.args.get('top_k', 5))
    matches = pipeline.search_by_face_image(img, top_k=top_k)
    return jsonify({
        "count": len(matches),
        "results": [{"score": m["score"],
                     "person": pipeline._safe_person(m["person"])} for m in matches]
    })


@app.route('/api/faces/register', methods=['POST'])
def register_face():
    if 'image' not in request.files or 'name' not in request.form:
        return jsonify({"error": "Provide 'image' and 'name'"}), 400
    name       = request.form['name'].strip()
    file_bytes = request.files['image'].read()
    nparr      = np.frombuffer(file_bytes, np.uint8)
    img        = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Cannot decode image"}), 400
    ref_path = os.path.join(BASE, 'static', 'faces', f'{name}.jpg')
    cv2.imwrite(ref_path, img)
    ok = pipeline.register_face_from_image(img, name)
    if not ok:
        return jsonify({"error": "No face detected in image"}), 422
    return jsonify({"ok": True, "name": name,
                    "message": f"'{name}' registered. Existing records updated."})


@app.route('/api/faces/library')
def face_library():
    with pipeline.face_library_lock:
        names = list(pipeline.face_library.keys())
    return jsonify({"count": len(names), "names": names})


@app.route('/api/search/color/<color>')
def search_by_color(color: str):
    top_k   = int(request.args.get('top_k', 20))
    results = pipeline.search_by_color(color, top_k=top_k)
    return jsonify({"color": color, "count": len(results),
                    "results": [pipeline._safe_person(p) for p in results]})


@app.route('/api/search/nl', methods=['GET', 'POST'])
def natural_language_search():
    if request.method == 'POST':
        data  = request.get_json(force=True) or {}
        query = data.get("query", "").strip()
    else:
        query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Provide ?q=… or POST {query:…}"}), 400
    result             = pipeline.execute_natural_query(query)
    result["results"]  = [pipeline._safe_person(p) for p in result["results"]]
    return jsonify(result)


@app.route('/api/persons')
def get_persons():
    cam   = request.args.get('cam')
    limit = int(request.args.get('limit', 200))
    return jsonify({
        "count":   len(pipeline.person_db),
        "results": pipeline.get_all_persons(cam=cam, limit=limit)
    })


@app.route('/api/persons/<int:gid>')
def get_person(gid: int):
    return search_by_id(gid)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  ABC Mall — Live Monitoring System")
    print("  Dashboard : http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)