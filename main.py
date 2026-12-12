import cv2
import os
import json
import time
import socket
from urllib.parse import urlparse
import numpy as np
from ultralytics import YOLO
from scipy.spatial.distance import cosine
from scipy.optimize import linear_sum_assignment
import torch
import torchvision.transforms as transforms
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort
import threading
import torchreid

# ── InsightFace (Phase 1 — Face Recognition) ──────────────────────────────────
try:
    import insightface
    from insightface.app import FaceAnalysis
    _INSIGHTFACE_OK = True
except ImportError:
    _INSIGHTFACE_OK = False
    print("[WARN] insightface not installed — face recognition disabled. "
          "Run: pip install insightface onnxruntime")

# =============================================================================
# GLOBALS
# =============================================================================
latest_frame_cam1 = None
latest_frame_cam2 = None
pipeline_done     = False
pipeline_running  = False

# Camera sources — set exclusively by the client via set_camera_urls(), which
# app.py calls with either DroidCam addresses or uploaded video file paths
# from the landing page. There is no built-in default: run_pipeline() refuses
# to start until both are set. Either source type is opened identically by
# cv2.VideoCapture() in process_camera() — no pipeline logic differs between
# them; camera_mode below is purely informational (dashboard display / logs).
cam1_url = None
cam2_url = None
camera_mode = "live"   # "live" | "file" — set alongside the URLs, cosmetic only
_camera_url_lock = threading.Lock()

BASE = os.path.dirname(os.path.abspath(__file__))

# Output directories
for d in ["static/outputs", "static/extracted/cam1", "static/extracted/cam2",
          "static/faces", "static/uploads", "data"]:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)

# =============================================================================
# REAL-TIME LIVE COUNTS
# =============================================================================
counts_lock = threading.Lock()
live_counts = {
    "cam1_active": 0, "cam1_total": 0,
    "cam2_active": 0, "cam2_total": 0,
    "matches": 0, "unique": 0,
    "cam1_done": False, "cam2_done": False,
    "cam1_status": "idle", "cam2_status": "idle",   # idle|connecting|running|done|error
    "cam1_error": None, "cam2_error": None,
}

# =============================================================================
# PERSON DATABASE  (Phase 2/3/4/5 — searchable registry)
# =============================================================================
#
#  person_db[global_id] = {
#    "global_id":    int,        # unique across both cameras
#    "display_id":   int,        # within-camera ID
#    "cam":          "cam1"|"cam2",
#    "first_seen":   float,      # epoch
#    "last_seen":    float,
#    "first_seen_str": str,
#    "last_seen_str":  str,
#    "reid_feature": list[float],
#    "face_embedding": list[float] | None,
#    "face_name":    str | None,   # from registered faces
#    "face_img":     str | None,   # relative path to face crop
#    "body_img":     str,          # relative path to body crop
#    "dominant_color": str,        # "red"|"blue"|"green"|"black"|"white"|"yellow"|"grey"|"brown"|"orange"|"pink"
#    "color_rgb":    [R,G,B],
#    "appearances":  list[dict],   # {cam, frame_time, thumbnail}
#    "cross_matched": bool,
#    "matched_global_id": int|None
#  }
#
person_db      = {}
person_db_lock = threading.Lock()
_global_id_counter = 0

# =============================================================================
# CROSS-CAM MATCHING
# =============================================================================
cross_cam_lock     = threading.Lock()
# Each entry is a dict of the modalities available for that display_id, so the
# cross-camera matcher can fuse them instead of relying on Re-ID alone:
#   { display_id: {"reid": np.ndarray, "color_rgb": [R,G,B], "face_emb": np.ndarray|None} }
cam1_feature_store = {}
cam2_feature_store = {}
matched_pairs      = set()
CROSS_CAM_THRESHOLD = 0.4

# ── Fusion weights for cross-camera matching ─────────────────────────────────
# score = weighted average of similarity across whichever modalities are
# present for a given pair (face is often missing — profile view, occlusion —
# so weights are renormalised over only the modalities actually available;
# see fused_match_cost()). These are the alpha/beta/gamma weights referenced
# in the paper's methodology section — tune via evaluation.py's grid search
# over a held-out validation split before reporting final numbers.
FUSION_WEIGHTS = {"reid": 0.70, "color": 0.15, "face": 0.15}

# =============================================================================
# REGISTERED FACE LIBRARY  (Phase 3 – search by face upload)
# Loaded from data/face_library.json  +  static/faces/<name>.jpg
# =============================================================================
face_library      = {}   # name → embedding (list[float])
face_library_lock = threading.Lock()

# =============================================================================
# INSIGHTFACE MODEL
# =============================================================================
face_app = None
if _INSIGHTFACE_OK:
    try:
        face_app = FaceAnalysis(name='buffalo_l',
                                providers=['CPUExecutionProvider'])
        face_app.prepare(ctx_id=0, det_size=(640, 640))
        print("[INFO] InsightFace loaded successfully.")
    except Exception as e:
        print(f"[WARN] InsightFace init failed: {e}")
        face_app = None

def _load_face_library():
    """Load pre-registered face embeddings from disk."""
    global face_library
    lib_path = os.path.join(BASE, "data", "face_library.json")
    if os.path.exists(lib_path):
        with open(lib_path) as f:
            raw = json.load(f)
        face_library = {k: np.array(v) for k, v in raw.items()}
        print(f"[INFO] Loaded {len(face_library)} registered faces.")

def save_face_library():
    lib_path = os.path.join(BASE, "data", "face_library.json")
    with face_library_lock:
        serialisable = {k: v.tolist() for k, v in face_library.items()}
    with open(lib_path, "w") as f:
        json.dump(serialisable, f)

def register_face_from_image(image_bgr: np.ndarray, name: str) -> bool:
    """
    Extract face embedding from image and add to the library.
    Returns True on success.
    """
    if face_app is None:
        return False
    faces = face_app.get(image_bgr)
    if not faces:
        return False
    emb = faces[0].embedding
    emb = emb / np.linalg.norm(emb)
    with face_library_lock:
        face_library[name] = emb
    # also update any existing person_db entries
    _rematch_faces_for_name(name, emb)
    save_face_library()
    return True

def _rematch_faces_for_name(name: str, emb: np.ndarray):
    """After registering a new face, retroactively tag any matching person."""
    FACE_THRESHOLD = 0.5
    with person_db_lock:
        for gid, person in person_db.items():
            if person.get("face_embedding") is None:
                continue
            dist = cosine(np.array(person["face_embedding"]), emb)
            if dist < FACE_THRESHOLD:
                if person.get("face_name") is None or dist < person.get("_face_dist", 1.0):
                    person["face_name"] = name
                    person["_face_dist"] = dist

_load_face_library()

# =============================================================================
# COLOUR DETECTION  (Phase 4)
# =============================================================================
_COLOUR_NAMES = {
    "red":    np.array([220,  50,  50]),
    "orange": np.array([230, 140,  40]),
    "yellow": np.array([220, 200,  40]),
    "green":  np.array([ 50, 160,  60]),
    "blue":   np.array([ 50,  80, 200]),
    "purple": np.array([130,  60, 180]),
    "pink":   np.array([220, 130, 160]),
    "brown":  np.array([120,  70,  40]),
    "white":  np.array([230, 230, 230]),
    "grey":   np.array([130, 130, 130]),
    "black":  np.array([ 30,  30,  30]),
}

def _dominant_clothing_color(body_crop_bgr: np.ndarray) -> tuple[str, list]:
    """
    Analyse the TORSO region (middle 50% height, 30–70% width) for dominant
    clothing colour. Returns (colour_name, [R,G,B]).
    """
    h, w = body_crop_bgr.shape[:2]
    y1 = int(h * 0.25)
    y2 = int(h * 0.70)
    x1 = int(w * 0.25)
    x2 = int(w * 0.75)
    torso = body_crop_bgr[y1:y2, x1:x2]
    if torso.size == 0:
        return "unknown", [128, 128, 128]

    # Convert to RGB and downsample for speed
    torso_rgb = cv2.cvtColor(torso, cv2.COLOR_BGR2RGB)
    small     = cv2.resize(torso_rgb, (20, 20))
    pixels    = small.reshape(-1, 3).astype(float)

    # Simple k-means-like: find cluster nearest mean
    mean_rgb = pixels.mean(axis=0)

    best_name, best_dist = "unknown", float("inf")
    for name, ref in _COLOUR_NAMES.items():
        d = np.linalg.norm(mean_rgb - ref)
        if d < best_dist:
            best_dist = d
            best_name = name

    return best_name, mean_rgb.astype(int).tolist()


# =============================================================================
# RESET
# =============================================================================
def reset_pipeline():
    global latest_frame_cam1, latest_frame_cam2, pipeline_done, pipeline_running
    global _global_id_counter

    latest_frame_cam1 = None
    latest_frame_cam2 = None
    pipeline_done     = False
    pipeline_running  = False
    _global_id_counter = 0

    with counts_lock:
        live_counts.update({
            "cam1_active": 0, "cam1_total": 0,
            "cam2_active": 0, "cam2_total": 0,
            "matches": 0, "unique": 0,
            "cam1_done": False, "cam2_done": False,
            "cam1_status": "idle", "cam2_status": "idle",
            "cam1_error": None, "cam2_error": None,
        })

    with cross_cam_lock:
        cam1_feature_store.clear()
        cam2_feature_store.clear()
        matched_pairs.clear()

    with person_db_lock:
        person_db.clear()


def set_camera_urls(cam1: str | None = None, cam2: str | None = None,
                     mode: str | None = None):
    """
    Store the two video sources the client selected on the landing page —
    either DroidCam stream URLs (mode="live") or uploaded video file paths
    (mode="file"). There is no default camera source anywhere in this
    module — run_pipeline() refuses to start until both cam1_url and
    cam2_url have been set through this function. Passing None/empty for
    one side leaves that side's existing value untouched (so a client can
    update just one camera). `mode` is purely informational (used for
    dashboard display / log messages) — process_camera() opens either kind
    of source identically via cv2.VideoCapture().
    """
    global cam1_url, cam2_url, camera_mode
    with _camera_url_lock:
        if cam1:
            cam1_url = cam1
        if cam2:
            cam2_url = cam2
        if mode in ("live", "file"):
            camera_mode = mode


# =============================================================================
# CAMERA CONNECTION TEST
# =============================================================================
# Worst-case time budget for a single test: TCP_TIMEOUT + STREAM_TIMEOUT ≈ 6s,
# intentionally kept under the landing page's 9s client-side abort so a real,
# specific answer from here normally beats the generic client-side timeout.
CAMERA_TEST_TCP_TIMEOUT    = 2.5   # seconds — raw socket reachability check
CAMERA_TEST_STREAM_TIMEOUT = 3.5   # seconds — opening the stream + 1st frame

def test_camera_connection(url: str) -> dict:
    """
    Reachability check for a single camera stream URL, used by the landing
    page before the pipeline starts. Opens the stream the same way
    process_camera() does and confirms a real frame comes through — all
    within a bounded time budget so a wrong IP or an offline phone fails
    fast with a specific reason instead of hanging the request.

    Returns {"ok": True, "message": ..., "width": int, "height": int}
         or {"ok": False, "message": "<specific reason>"}
    """
    url = (url or "").strip()
    if not url:
        return {"ok": False, "message": "No camera URL provided"}

    parse_target = url if "://" in url else "http://" + url
    parsed = urlparse(parse_target)
    host   = parsed.hostname
    port   = parsed.port or 80

    if not host:
        return {"ok": False, "message": "Could not parse a host/IP from that address"}

    # ── Stage 1: raw TCP reachability ───────────────────────────────────────
    # Turns a wrong-IP case (which OpenCV/FFmpeg can otherwise take 30s+ to
    # give up on) into a quick, specific error.
    try:
        with socket.create_connection((host, port), timeout=CAMERA_TEST_TCP_TIMEOUT):
            pass
    except socket.timeout:
        return {"ok": False,
                "message": f"Timed out connecting to {host}:{port} — check the phone is "
                           f"powered on, DroidCam is open, and the IP is correct"}
    except OSError as e:
        reason = e.strerror or "connection refused"
        return {"ok": False, "message": f"Cannot reach {host}:{port} ({reason})"}

    # ── Stage 2: open the actual video stream and read one frame ───────────
    outcome = {}

    def _open_and_read():
        cap = cv2.VideoCapture()
        try:
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(CAMERA_TEST_STREAM_TIMEOUT * 1000))
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(CAMERA_TEST_STREAM_TIMEOUT * 1000))
        except Exception:
            pass   # older OpenCV builds may not support these — safe to skip
        cap.open(url)

        if not cap.isOpened():
            outcome['error'] = ("Port is open, but no video stream was found — "
                                 "start DroidCam's video feed on the phone")
            cap.release()
            return

        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            outcome['error'] = "Connected, but no video frame was received"
            return

        h, w = frame.shape[:2]
        outcome['ok'], outcome['width'], outcome['height'] = True, w, h

    t = threading.Thread(target=_open_and_read, daemon=True)
    t.start()
    t.join(CAMERA_TEST_STREAM_TIMEOUT)

    if t.is_alive():
        # Still stuck inside a blocking OpenCV call — stop waiting on it.
        # The thread can't be forcibly killed, but it won't block this
        # response (or the server) any further; it's abandoned as a daemon.
        return {"ok": False, "message": "Camera opened but took too long to deliver a frame"}

    if outcome.get('ok'):
        return {
            "ok": True,
            "message": f"Camera connected ({outcome['width']}×{outcome['height']})",
            "width": outcome['width'],
            "height": outcome['height'],
        }

    return {"ok": False, "message": outcome.get('error', 'Could not connect to camera')}


def test_video_file(path: str) -> dict:
    """
    Validate an uploaded video file the same way test_camera_connection()
    validates a live stream: open it and confirm a real frame comes through.
    Also reports duration/frame count, which is only meaningful for a
    finite file (a live stream has no known length).

    Returns {"ok": True, "message": ..., "width", "height",
             "duration_sec", "frame_count", "fps"}
         or {"ok": False, "message": "<specific reason>"}
    """
    if not path or not os.path.isfile(path):
        return {"ok": False, "message": "Uploaded file not found on server"}

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return {"ok": False, "message": "Could not open video — the file may be corrupt "
                                         "or in an unsupported codec"}

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return {"ok": False, "message": "Opened the file, but no video frame was received"}

    h, w = frame.shape[:2]
    fps         = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration    = (frame_count / fps) if fps > 0 and frame_count > 0 else None
    cap.release()

    return {
        "ok": True,
        "message": f"Video ready ({w}×{h}"
                    + (f", {duration:.0f}s" if duration else "") + ")",
        "width": w,
        "height": h,
        "fps": round(fps, 1) if fps else None,
        "frame_count": frame_count or None,
        "duration_sec": round(duration, 1) if duration else None,
    }


# =============================================================================
# LIVE CROSS-CAM MATCHING
# =============================================================================
def _recompute_live_unique():
    if not cam1_feature_store or not cam2_feature_store:
        live_counts["matches"] = 0
        live_counts["unique"]  = (live_counts["cam1_total"] +
                                  live_counts["cam2_total"])
        return

    # Fused cost matrix (Re-ID + colour + face, weights renormalised per-pair
    # for whichever modalities are actually available) replaces the old
    # Re-ID-only cosine distance matrix.
    cost_matrix, _, _ = build_fused_cost_matrix(cam1_feature_store, cam2_feature_store)
    rows, cols = linear_sum_assignment(cost_matrix)

    matches = sum(1 for r, c in zip(rows, cols)
                  if cost_matrix[r][c] < CROSS_CAM_THRESHOLD)

    live_counts["matches"] = matches
    live_counts["unique"]  = max(0, live_counts["cam1_total"] +
                                    live_counts["cam2_total"] - matches)


# =============================================================================
# ReID MODEL (OSNet)
# =============================================================================
print("Loading ReID model…")
reid_model = torchreid.models.build_model(
    name='osnet_x1_0', num_classes=1000, pretrained=True)
reid_model.eval()

_reid_transform = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
feature_lock = threading.Lock()

def extract_feature(img_bgr: np.ndarray) -> np.ndarray:
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = _reid_transform(Image.fromarray(img)).unsqueeze(0)
    with torch.no_grad():
        feat = reid_model(img).cpu().numpy().flatten()
    return feat / np.linalg.norm(feat)


# =============================================================================
# MULTI-MODAL FUSION FOR CROSS-CAMERA MATCHING
# =============================================================================
# The previous version of this pipeline matched people across cameras using
# ONLY the OSNet Re-ID embedding (cosine distance). This section fuses three
# independent signals — body appearance (Re-ID), clothing colour, and face
# embedding — into a single similarity score. Modalities that are unavailable
# for a given pair (most commonly: no face detected for one or both sides,
# e.g. side/rear view) are dropped and the remaining weights are renormalised,
# rather than penalising the pair for a modality neither side can supply.
#
# This is the "fused_match_cost" referenced in the paper's Method section —
# evaluation.py runs the ablation (reid-only / +color / +face / all three)
# and the threshold/weight sweep used to report the results table.

def _color_similarity(rgb1, rgb2) -> float:
    """
    Similarity in [0, 1] between two dominant-clothing-colour RGB triples.
    1.0 = identical colour, 0.0 = maximally different (black vs white).
    """
    a = np.asarray(rgb1, dtype=float)
    b = np.asarray(rgb2, dtype=float)
    dist     = np.linalg.norm(a - b)
    max_dist = np.linalg.norm([255.0, 255.0, 255.0])   # black↔white diagonal
    return float(max(0.0, 1.0 - dist / max_dist))


def _face_similarity(emb1, emb2):
    """
    Cosine similarity in [0, 1] between two face embeddings, or None if
    either side has no face embedding (face wasn't detected/registered).
    Returning None (not 0) is what lets fused_match_cost() renormalise the
    weights instead of treating "no face available" as "faces don't match".
    """
    if emb1 is None or emb2 is None:
        return None
    e1 = np.asarray(emb1, dtype=float)
    e2 = np.asarray(emb2, dtype=float)
    sim = 1.0 - cosine(e1, e2)
    return float(max(0.0, min(1.0, sim)))


def fused_match_cost(entry1: dict, entry2: dict,
                      weights: dict = FUSION_WEIGHTS,
                      use_reid: bool = True,
                      use_color: bool = True,
                      use_face: bool = True) -> float:
    """
    Fused cross-camera matching COST (lower = more likely same person),
    combining Re-ID, clothing colour, and face similarity.

    entry1 / entry2: dicts with keys "reid" (np.ndarray), "color_rgb"
                      ([R,G,B]), and optionally "face_emb" (np.ndarray|None).
    use_reid/use_color/use_face: toggles for the ablation study in
                      evaluation.py — set False to exclude a modality
                      entirely (distinct from it being "unavailable" per row).

    Returns: cost in [0, 1], i.e. (1 - fused similarity). Feed this straight
    into the same Hungarian-algorithm cost matrix that previously held raw
    Re-ID cosine distances.
    """
    sims = {}

    if use_reid:
        reid_dist = cosine(entry1["reid"], entry2["reid"])
        sims["reid"] = 1.0 - reid_dist

    if use_color and entry1.get("color_rgb") is not None and entry2.get("color_rgb") is not None:
        sims["color"] = _color_similarity(entry1["color_rgb"], entry2["color_rgb"])

    if use_face:
        face_sim = _face_similarity(entry1.get("face_emb"), entry2.get("face_emb"))
        if face_sim is not None:
            sims["face"] = face_sim

    if not sims:
        # Nothing usable at all (shouldn't happen if use_reid=True) — treat
        # as maximally dissimilar rather than crashing.
        return 1.0

    active_weights = {k: weights.get(k, 0.0) for k in sims}
    total_w = sum(active_weights.values())
    if total_w <= 0:
        # All active-modality weights are zero — fall back to a plain mean.
        fused_sim = sum(sims.values()) / len(sims)
    else:
        fused_sim = sum(sims[k] * active_weights[k] for k in sims) / total_w

    return float(max(0.0, min(1.0, 1.0 - fused_sim)))


def build_fused_cost_matrix(store1: dict, store2: dict, **fusion_kwargs) -> tuple:
    """
    Build the Hungarian-algorithm cost matrix between two feature stores
    (cam1_feature_store-shaped dicts) using fused_match_cost() instead of
    plain Re-ID cosine distance.

    Returns (cost_matrix, keys1, keys2) where keys1/keys2 are the display_id
    lists in row/column order matching the matrix.
    """
    keys1 = list(store1.keys())
    keys2 = list(store2.keys())
    if not keys1 or not keys2:
        return np.zeros((len(keys1), len(keys2))), keys1, keys2

    cost = np.zeros((len(keys1), len(keys2)))
    for i, k1 in enumerate(keys1):
        for j, k2 in enumerate(keys2):
            cost[i, j] = fused_match_cost(store1[k1], store2[k2], **fusion_kwargs)
    return cost, keys1, keys2


# =============================================================================
# FACE EXTRACTION HELPER
# =============================================================================
FACE_MATCH_THRESHOLD = 0.50   # cosine distance < this → same person

def _extract_and_match_face(body_crop_bgr: np.ndarray) -> tuple:
    """
    Returns (embedding_or_None, matched_name_or_None, face_img_bgr_or_None)
    """
    if face_app is None:
        return None, None, None

    faces = face_app.get(body_crop_bgr)
    if not faces:
        return None, None, None

    face     = faces[0]
    emb      = face.embedding / np.linalg.norm(face.embedding)
    bbox     = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    face_img = body_crop_bgr[max(0, y1):y2, max(0, x1):x2]

    # Match against registered library
    matched_name = None
    best_dist    = FACE_MATCH_THRESHOLD
    with face_library_lock:
        for name, ref_emb in face_library.items():
            d = cosine(emb, ref_emb)
            if d < best_dist:
                best_dist    = d
                matched_name = name

    return emb.tolist(), matched_name, face_img


# =============================================================================
# GLOBAL ID ALLOCATION
# =============================================================================
_gid_lock = threading.Lock()

def _next_global_id() -> int:
    global _global_id_counter
    with _gid_lock:
        _global_id_counter += 1
        return _global_id_counter


# =============================================================================
# CAMERA PROCESSING
# =============================================================================
REID_THRESHOLD = 0.25

def process_camera(video_path: str, cam: str, tracker, detector):
    global latest_frame_cam1, latest_frame_cam2

    with counts_lock:
        live_counts[f"{cam}_status"] = "connecting"
        live_counts[f"{cam}_error"]  = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        with counts_lock:
            live_counts[f"{cam}_status"] = "error"
            live_counts[f"{cam}_error"]  = f"Could not open video source: {video_path}"
            live_counts[f"{cam}_done"]   = True
        return [], 0

    width  = int(cap.get(3))
    height = int(cap.get(4))
    fps    = int(cap.get(5)) or 25

    out = cv2.VideoWriter(
        os.path.join(BASE, f"static/outputs/{cam}.mp4"),
        cv2.VideoWriter_fourcc(*'mp4v'),
        max(1, fps // 3),
        (width, height)
    )

    with counts_lock:
        live_counts[f"{cam}_status"] = "running"

    id_mapping      = {}   # DeepSort track_id → display_id
    next_id         = 1
    track_features  = {}
    seen_ids        = set()
    display_to_gid  = {}   # display_id → global_id
    got_first_frame = False
    # ── Screenshot quality tracker ──────────────────────────────────────────
    # Stores the pixel-area of the best crop saved so far for each display_id.
    # Whenever a larger (better-framed) crop is seen, the screenshot is updated.
    # Detection/tracking logic is NOT changed — only which crop frame is saved.
    best_crop_areas = {}   # display_id → int (pixel area of saved screenshot)

    while True:
        ret, frame = cap.read()
        if not ret:
            if not got_first_frame:
                # Stream opened but never actually delivered a frame — that's
                # a connection failure, not a normal end-of-stream.
                with counts_lock:
                    live_counts[f"{cam}_status"] = "error"
                    live_counts[f"{cam}_error"]  = "Camera opened, but no video frames were received"
            break
        got_first_frame = True

        results    = detector(frame, classes=[0], conf=0.5, iou=0.5, verbose=False)
        detections = []
        for r in results:
            for box, score in zip(r.boxes.xyxy.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                if w < 30 or h < 60:
                    continue
                detections.append(([x1, y1, w, h], float(score), 'person'))

        tracks     = tracker.update_tracks(detections, frame=frame)
        active_ids = set()

        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            ds_id      = track.track_id
            l, t, r, b = map(int, track.to_ltrb())
            crop       = frame[t:b, l:r]
            if crop.size == 0:
                continue

            # ── Within-camera ReID ─────────────────────────────────────────
            if ds_id not in id_mapping:
                with feature_lock:
                    feat = extract_feature(crop)

                best_match, best_dist = None, REID_THRESHOLD
                for did, f in track_features.items():
                    d = cosine(feat, f)
                    if d < best_dist:
                        best_dist, best_match = d, did

                if best_match is not None:
                    id_mapping[ds_id] = best_match
                    updated = track_features[best_match] * 0.7 + feat * 0.3
                    track_features[best_match] = updated / np.linalg.norm(updated)
                else:
                    id_mapping[ds_id] = next_id
                    next_id += 1

                track_features[id_mapping[ds_id]] = feat

            display_id = id_mapping[ds_id]
            active_ids.add(display_id)

            # ── Best-crop screenshot update (runs for ALL frames, not just first) ──
            # Saves/overwrites the screenshot whenever a larger crop is detected,
            # so the stored image shows the person fully in-frame rather than the
            # first (often partial) detection.  Detection methodology is unchanged.
            crop_area = crop.shape[0] * crop.shape[1]
            if crop_area > best_crop_areas.get(display_id, 0) and crop.size > 0:
                best_crop_areas[display_id] = crop_area
                body_path = os.path.join(BASE,
                    f"static/extracted/{cam}/person_{display_id}.jpg")
                cv2.imwrite(body_path, crop)
                # Keep person_db body_img path in sync if person already registered
                gid_for_update = display_to_gid.get(display_id)
                if gid_for_update:
                    with person_db_lock:
                        if gid_for_update in person_db:
                            person_db[gid_for_update]["body_img"] = (
                                f"static/extracted/{cam}/person_{display_id}.jpg"
                            )

            # ── New person ─────────────────────────────────────────────────
            if display_id not in seen_ids:
                seen_ids.add(display_id)
                gid = _next_global_id()
                display_to_gid[display_id] = gid

                # body_path set above in best-crop block (already written)
                body_path = os.path.join(BASE,
                    f"static/extracted/{cam}/person_{display_id}.jpg")

                # Dominant clothing colour
                color_name, color_rgb = _dominant_clothing_color(crop)

                # Face recognition (non-blocking: run in current thread)
                face_emb, face_name, face_img = _extract_and_match_face(crop)

                face_img_path = None
                if face_img is not None and face_img.size > 0:
                    face_img_path = (f"static/extracted/{cam}/"
                                     f"face_{display_id}.jpg")
                    cv2.imwrite(os.path.join(BASE, face_img_path), face_img)

                now     = time.time()
                now_str = time.strftime("%H:%M:%S", time.localtime(now))

                person_entry = {
                    "global_id":       gid,
                    "display_id":      display_id,
                    "cam":             cam,
                    "first_seen":      now,
                    "last_seen":       now,
                    "first_seen_str":  now_str,
                    "last_seen_str":   now_str,
                    "reid_feature":    track_features[display_id].tolist(),
                    "face_embedding":  face_emb,
                    "face_name":       face_name,
                    "face_img":        face_img_path,
                    "body_img":        f"static/extracted/{cam}/person_{display_id}.jpg",
                    "dominant_color":  color_name,
                    "color_rgb":       color_rgb,
                    "appearances":     [{"cam": cam, "time": now_str}],
                    "cross_matched":   False,
                    "matched_global_id": None,
                }

                with person_db_lock:
                    person_db[gid] = person_entry

                # Update live counts
                with counts_lock:
                    live_counts[f"{cam}_total"] = len(seen_ids)

                with cross_cam_lock:
                    store = cam1_feature_store if cam == "cam1" else cam2_feature_store
                    store[display_id] = {
                        "reid":      track_features[display_id],
                        "color_rgb": color_rgb,
                        "face_emb":  np.array(face_emb) if face_emb is not None else None,
                    }
                    with counts_lock:
                        _recompute_live_unique()

            else:
                # Update last_seen and appearance log
                gid = display_to_gid.get(display_id)
                if gid:
                    now     = time.time()
                    now_str = time.strftime("%H:%M:%S", time.localtime(now))
                    with person_db_lock:
                        if gid in person_db:
                            person_db[gid]["last_seen"]     = now
                            person_db[gid]["last_seen_str"] = now_str

            # Active count
            with counts_lock:
                live_counts[f"{cam}_active"] = len(active_ids)

            # Draw HUD on frame
            label = face_name if face_name else f"ID {display_id}"
            cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
            cv2.putText(frame, label, (l, t - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # HUD overlay
        with counts_lock:
            c1a = live_counts["cam1_active"]; c2a = live_counts["cam2_active"]
            c1t = live_counts["cam1_total"];  c2t = live_counts["cam2_total"]
            mtc = live_counts["matches"];     unq = live_counts["unique"]

        hud = ([f"[CAM1] Active:{c1a} Total:{c1t}",
                f"[CAM2] Active:{c2a} Total:{c2t}",
                f"Matches:{mtc} | Unique:{unq}"]
               if cam == "cam1" else
               [f"[CAM2] Active:{c2a} Total:{c2t}",
                f"[CAM1] Active:{c1a} Total:{c1t}",
                f"Matches:{mtc} | Unique:{unq}"])

        for i, line in enumerate(hud):
            cv2.putText(frame, line, (10, 30 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

        if cam == "cam1":
            latest_frame_cam1 = frame.copy()
        else:
            latest_frame_cam2 = frame.copy()

        out.write(frame)

    cap.release()
    out.release()

    with counts_lock:
        live_counts[f"{cam}_done"] = True
        if live_counts[f"{cam}_status"] == "running":
            live_counts[f"{cam}_status"] = "done"

    return list(track_features.values()), len(seen_ids)


# =============================================================================
# SEARCH ENGINE  (Phases 2–5)
# =============================================================================

def search_by_id(global_id: int) -> dict | None:
    """Phase 2 – return person record by global ID."""
    with person_db_lock:
        return dict(person_db.get(global_id, {})) or None


def search_by_display_id(display_id: int, cam: str | None = None) -> list[dict]:
    """Return all persons with given display_id (optionally filtered by cam)."""
    with person_db_lock:
        results = []
        for p in person_db.values():
            if p["display_id"] == display_id:
                if cam is None or p["cam"] == cam:
                    results.append(dict(p))
        return results


def search_by_face_image(image_bgr: np.ndarray,
                         top_k: int = 5) -> list[dict]:
    """
    Phase 3 – find persons whose face matches the uploaded image.
    Returns top_k results sorted by similarity.
    """
    if face_app is None:
        return []

    faces = face_app.get(image_bgr)
    if not faces:
        return []

    query_emb = faces[0].embedding / np.linalg.norm(faces[0].embedding)

    scored = []
    with person_db_lock:
        for p in person_db.values():
            if p.get("face_embedding") is None:
                continue
            dist  = cosine(query_emb, np.array(p["face_embedding"]))
            score = round(1 - dist, 4)
            if score > 0.40:
                scored.append((score, dict(p)))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"score": s, "person": p} for s, p in scored[:top_k]]


def search_by_color(color_query: str, top_k: int = 20) -> list[dict]:
    """
    Phase 4 – return persons whose dominant clothing colour matches query.
    Supports partial match (e.g. "red" matches "red").
    """
    q = color_query.strip().lower()
    with person_db_lock:
        return [dict(p) for p in person_db.values()
                if q in p.get("dominant_color", "").lower()][:top_k]


def search_by_name(name_query: str) -> list[dict]:
    """Return persons whose recognised face name contains the query string."""
    q = name_query.strip().lower()
    with person_db_lock:
        return [dict(p) for p in person_db.values()
                if p.get("face_name") and q in p["face_name"].lower()]


def search_by_time_range(after_str: str | None = None,
                         before_str: str | None = None) -> list[dict]:
    """
    Return persons first seen within a time range.
    after_str / before_str: "HH:MM" or "HH:MM:SS"
    """
    def _to_sec(s: str) -> float:
        parts = list(map(int, s.split(":")))
        if len(parts) == 2:
            return parts[0] * 3600 + parts[1] * 60
        return parts[0] * 3600 + parts[1] * 60 + parts[2]

    results = []
    with person_db_lock:
        for p in person_db.values():
            ts_str = p.get("first_seen_str", "00:00:00")
            ts     = _to_sec(ts_str)
            if after_str and ts < _to_sec(after_str):
                continue
            if before_str and ts > _to_sec(before_str):
                continue
            results.append(dict(p))
    return results


# =============================================================================
# NATURAL LANGUAGE SEARCH PARSER  (Phase 5)
# =============================================================================
import re

_COLOR_KEYWORDS = set(_COLOUR_NAMES.keys())

def parse_natural_query(query: str) -> dict:
    """
    Parse a free-text query into a structured search intent.
    Returns a dict with keys: type, params.
    
    Examples:
      "Find all appearances of Yogendra"   → {type: "name",   params: {name: "Yogendra"}}
      "Find red shirt person"              → {type: "color",  params: {color: "red"}}
      "Show Person ID 12"                  → {type: "id",     params: {id: 12}}
      "Show all entries after 5 PM"        → {type: "time",   params: {after: "17:00"}}
      "Show all entries before 3:30 PM"    → {type: "time",   params: {before: "15:30"}}
    """
    q = query.strip().lower()

    # ── Person ID ──────────────────────────────────────────────────────────────
    id_match = re.search(r'\b(?:id|person\s*id|#)\s*(\d+)', q)
    if id_match:
        return {"type": "id", "params": {"id": int(id_match.group(1))}}

    # ── Time range ─────────────────────────────────────────────────────────────
    time_match = re.search(
        r'(after|before|since|until)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', q)
    if time_match:
        direction = time_match.group(1)
        hour      = int(time_match.group(2))
        minute    = int(time_match.group(3) or 0)
        meridiem  = time_match.group(4) or ""
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        time_str = f"{hour:02d}:{minute:02d}"
        if direction in ("after", "since"):
            return {"type": "time", "params": {"after": time_str}}
        else:
            return {"type": "time", "params": {"before": time_str}}

    # ── Colour ─────────────────────────────────────────────────────────────────
    for color in _COLOR_KEYWORDS:
        if color in q:
            return {"type": "color", "params": {"color": color}}

    # ── Name (must come after colour to avoid "find green") ───────────────────
    name_match = re.search(
        r'(?:find|show|search|all\s+appearances\s+of|appearances\s+of)\s+([a-zA-Z][a-zA-Z\s]{1,30})', q)
    if name_match:
        name = name_match.group(1).strip().title()
        return {"type": "name", "params": {"name": name}}

    return {"type": "unknown", "params": {}}


def execute_natural_query(query: str) -> dict:
    """
    Parse the query, execute the appropriate search, and return results + meta.
    """
    intent  = parse_natural_query(query)
    results = []

    if intent["type"] == "id":
        p = search_by_id(intent["params"]["id"])
        results = [p] if p else []

    elif intent["type"] == "color":
        results = search_by_color(intent["params"]["color"])

    elif intent["type"] == "name":
        results = search_by_name(intent["params"]["name"])

    elif intent["type"] == "time":
        params = intent["params"]
        results = search_by_time_range(
            after_str=params.get("after"),
            before_str=params.get("before"))

    return {
        "query":   query,
        "intent":  intent,
        "count":   len(results),
        "results": results,
    }


# =============================================================================
# GET ALL PERSONS  (for gallery view)
# =============================================================================
def get_all_persons(cam: str | None = None,
                    limit: int = 200) -> list[dict]:
    with person_db_lock:
        persons = list(person_db.values())
    if cam:
        persons = [p for p in persons if p["cam"] == cam]
    persons.sort(key=lambda x: x["first_seen"])
    return [_safe_person(p) for p in persons[:limit]]


def _safe_person(p: dict) -> dict:
    """Strip non-serialisable numpy arrays before sending to JSON."""
    out = dict(p)
    out.pop("reid_feature",    None)
    out.pop("face_embedding",  None)
    out.pop("_face_dist",      None)
    return out


# =============================================================================
# SESSION EXPORT  (for offline evaluation — see evaluation.py)
# =============================================================================
def export_session_for_eval(out_path: str | None = None) -> dict:
    """
    Dump the current session's cross-camera feature stores to a JSON file
    that evaluation.py can load. This is what you run right after a real
    recorded session (before calling reset_pipeline() again) to capture the
    embeddings you'll later pair with your hand-labelled ground-truth
    matches for the paper's results/ablation tables.

    Ground truth itself is NOT generated here — you must manually review the
    session (video + gallery) and record which cam1_display_id truly
    corresponds to which cam2_display_id. See evaluation.py's
    GROUND_TRUTH_TEMPLATE for the expected format.
    """
    def _serialise_store(store: dict) -> dict:
        out = {}
        for did, entry in store.items():
            out[str(did)] = {
                "reid":      np.asarray(entry["reid"]).tolist(),
                "color_rgb": list(entry["color_rgb"]) if entry.get("color_rgb") is not None else None,
                "face_emb":  np.asarray(entry["face_emb"]).tolist() if entry.get("face_emb") is not None else None,
            }
        return out

    with cross_cam_lock:
        payload = {
            "cam1_feature_store": _serialise_store(cam1_feature_store),
            "cam2_feature_store": _serialise_store(cam2_feature_store),
            "fusion_weights_used": FUSION_WEIGHTS,
            "cross_cam_threshold_used": CROSS_CAM_THRESHOLD,
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    if out_path is None:
        results_dir = os.path.join(BASE, "results")
        os.makedirs(results_dir, exist_ok=True)
        out_path = os.path.join(results_dir, f"session_export_{int(time.time())}.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[INFO] Session exported for evaluation → {out_path}")
    return payload


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def run_pipeline():
    global pipeline_done, pipeline_running

    # The client (landing page) must supply both video sources via
    # set_camera_urls() before this is called — there is no default source.
    if not cam1_url or not cam2_url:
        with counts_lock:
            live_counts["cam1_status"] = "error"
            live_counts["cam2_status"] = "error"
            live_counts["cam1_error"]  = live_counts["cam1_error"] or "No video source set for cam1"
            live_counts["cam2_error"]  = live_counts["cam2_error"] or "No video source set for cam2"
        pipeline_running = False
        pipeline_done    = True
        print("[ERROR] run_pipeline() called without video sources set — aborting.")
        return

    pipeline_running = True
    _load_face_library()
    print(f"[INFO] Camera mode: {camera_mode}")
    print(f"[INFO] Cam1 source: {cam1_url}")
    print(f"[INFO] Cam2 source: {cam2_url}")

    detector1 = YOLO("yolov8s.pt")
    detector2 = YOLO("yolov8s.pt")

    tracker_cfg = dict(max_age=120, n_init=5,
                       max_cosine_distance=0.2, nn_budget=500)
    tracker1 = DeepSort(**tracker_cfg)
    tracker2 = DeepSort(**tracker_cfg)

    result = {}

    def cam1(): result['cam1'] = process_camera(cam1_url, "cam1", tracker1, detector1)
    def cam2(): result['cam2'] = process_camera(cam2_url, "cam2", tracker2, detector2)

    t1 = threading.Thread(target=cam1)
    t2 = threading.Thread(target=cam2)
    t1.start(); t2.start()
    t1.join();  t2.join()

    with cross_cam_lock:
        with counts_lock:
            _recompute_live_unique()

    # Mark cross-matched persons in the DB (final pass, fused Re-ID+colour+face)
    with cross_cam_lock:
        if cam1_feature_store and cam2_feature_store:
            mat, keys1, keys2 = build_fused_cost_matrix(cam1_feature_store, cam2_feature_store)
            rows, cols = linear_sum_assignment(mat)
            for r, c in zip(rows, cols):
                if mat[r][c] < CROSS_CAM_THRESHOLD:
                    d1, d2 = keys1[r], keys2[c]
                    with person_db_lock:
                        gid1 = next((p["global_id"] for p in person_db.values()
                                     if p["cam"] == "cam1" and p["display_id"] == d1), None)
                        gid2 = next((p["global_id"] for p in person_db.values()
                                     if p["cam"] == "cam2" and p["display_id"] == d2), None)
                        for p in person_db.values():
                            if p["cam"] == "cam1" and p["display_id"] == d1:
                                p["cross_matched"]      = True
                                p["matched_global_id"]  = gid2
                            if p["cam"] == "cam2" and p["display_id"] == d2:
                                p["cross_matched"]      = True
                                p["matched_global_id"]  = gid1

    pipeline_running = False
    pipeline_done    = True
    print("\n✓ Pipeline complete. Person DB size:", len(person_db))