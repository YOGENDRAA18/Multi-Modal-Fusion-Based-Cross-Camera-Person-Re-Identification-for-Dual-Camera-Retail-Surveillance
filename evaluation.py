"""
evaluation.py
=============
Offline evaluation harness for the fused cross-camera person-matching method
in main.py (fused_match_cost / build_fused_cost_matrix).

This is deliberately standalone — it does NOT import main.py, so it doesn't
need YOLO/OSNet/InsightFace/torch loaded just to crunch numbers on already
-extracted embeddings. It re-implements the same fusion math on plain
numpy arrays loaded from a session export.

WORKFLOW
--------
1. Run a real recording session through the pipeline (both cameras).
2. Call POST /api/export_session (or pipeline.export_session_for_eval())
   to dump embeddings to data/session_export_<ts>.json.
3. Manually review the session (video + gallery in the dashboard) and build
   a ground-truth file listing which cam1 display_id truly is the same
   person as which cam2 display_id. See GROUND_TRUTH_TEMPLATE below.
4. Run this script:
       python evaluation.py --session data/session_export_123.json \
                             --ground_truth data/ground_truth.json
   It prints:
     - a threshold sweep (precision/recall/F1 vs threshold) for the full
       fused method
     - an ablation table (reid-only / +color / +face / all three)
     - a small weight grid-search suggestion (best alpha/beta/gamma by F1)
     - Rank-1 retrieval accuracy (treating cam1 as queries, cam2 as gallery)
   and writes results/*.csv you can paste straight into the paper's tables.

GROUND TRUTH FORMAT
--------------------
{
  "matches": [
    {"cam1_display_id": 3, "cam2_display_id": 7},
    {"cam1_display_id": 5, "cam2_display_id": 2}
  ]
}
Any (cam1_id, cam2_id) pair NOT listed is treated as a true non-match.
This is the standard closed-world assumption for small hand-labelled
Re-ID validation sets — state this assumption explicitly in the paper.
"""

import argparse
import csv
import itertools
import json
import os

import numpy as np
from scipy.spatial.distance import cosine
from scipy.optimize import linear_sum_assignment

GROUND_TRUTH_TEMPLATE = {
    "matches": [
        {"cam1_display_id": 1, "cam2_display_id": 1},
        {"cam1_display_id": 2, "cam2_display_id": 4},
    ]
}


# =============================================================================
# FUSION MATH (mirrors main.py's fused_match_cost — kept in sync manually;
# if you change the weighting/logic in main.py, mirror it here)
# =============================================================================
def _color_similarity(rgb1, rgb2) -> float:
    a, b = np.asarray(rgb1, dtype=float), np.asarray(rgb2, dtype=float)
    dist = np.linalg.norm(a - b)
    return float(max(0.0, 1.0 - dist / np.linalg.norm([255.0, 255.0, 255.0])))


def _face_similarity(emb1, emb2):
    if emb1 is None or emb2 is None:
        return None
    sim = 1.0 - cosine(np.asarray(emb1, dtype=float), np.asarray(emb2, dtype=float))
    return float(max(0.0, min(1.0, sim)))


def fused_match_cost(entry1: dict, entry2: dict, weights: dict,
                      use_reid=True, use_color=True, use_face=True) -> float:
    sims = {}
    if use_reid:
        sims["reid"] = 1.0 - cosine(np.asarray(entry1["reid"]), np.asarray(entry2["reid"]))
    if use_color and entry1.get("color_rgb") is not None and entry2.get("color_rgb") is not None:
        sims["color"] = _color_similarity(entry1["color_rgb"], entry2["color_rgb"])
    if use_face:
        fs = _face_similarity(entry1.get("face_emb"), entry2.get("face_emb"))
        if fs is not None:
            sims["face"] = fs

    if not sims:
        return 1.0

    w = {k: weights.get(k, 0.0) for k in sims}
    total_w = sum(w.values())
    fused_sim = (sum(sims[k] * w[k] for k in sims) / total_w) if total_w > 0 \
                else sum(sims.values()) / len(sims)
    return float(max(0.0, min(1.0, 1.0 - fused_sim)))


def build_cost_matrix(store1, store2, weights, **modality_flags):
    keys1, keys2 = list(store1.keys()), list(store2.keys())
    cost = np.zeros((len(keys1), len(keys2)))
    for i, k1 in enumerate(keys1):
        for j, k2 in enumerate(keys2):
            cost[i, j] = fused_match_cost(store1[k1], store2[k2], weights, **modality_flags)
    return cost, keys1, keys2


# =============================================================================
# DATA LOADING
# =============================================================================
def load_session(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    return data["cam1_feature_store"], data["cam2_feature_store"]


def load_ground_truth(path: str) -> set:
    with open(path) as f:
        data = json.load(f)
    return {(str(m["cam1_display_id"]), str(m["cam2_display_id"])) for m in data["matches"]}


# =============================================================================
# METRICS
# =============================================================================
def evaluate_at_threshold(cost_matrix, keys1, keys2, gt_pairs: set, threshold: float) -> dict:
    """
    Runs Hungarian assignment, keeps pairs under `threshold`, compares to
    ground truth. Returns precision/recall/F1/TP/FP/FN counts.
    """
    if cost_matrix.size == 0:
        return {"threshold": threshold, "precision": 0.0, "recall": 0.0,
                "f1": 0.0, "tp": 0, "fp": 0, "fn": len(gt_pairs)}

    rows, cols = linear_sum_assignment(cost_matrix)
    predicted = {(keys1[r], keys2[c]) for r, c in zip(rows, cols)
                 if cost_matrix[r][c] < threshold}

    tp = len(predicted & gt_pairs)
    fp = len(predicted - gt_pairs)
    fn = len(gt_pairs - predicted)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {"threshold": round(threshold, 3), "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def threshold_sweep(store1, store2, gt_pairs, weights, thresholds=None, **modality_flags) -> list:
    if thresholds is None:
        thresholds = np.arange(0.05, 1.00, 0.05)
    cost_matrix, keys1, keys2 = build_cost_matrix(store1, store2, weights, **modality_flags)
    return [evaluate_at_threshold(cost_matrix, keys1, keys2, gt_pairs, t) for t in thresholds]


def best_f1_row(rows: list) -> dict:
    return max(rows, key=lambda r: r["f1"]) if rows else {}


def rank1_accuracy(store1, store2, gt_pairs, weights, **modality_flags) -> float:
    """
    Treat cam1 entries as queries and cam2 entries as the gallery. For each
    query with a known ground-truth match present in the gallery, check
    whether the LOWEST-cost gallery candidate is the correct one.
    Standard Re-ID-style Rank-1 metric (distinct from the Hungarian
    one-to-one assignment used for the F1 table above).
    """
    gt_by_query = {c1: c2 for c1, c2 in gt_pairs}
    keys2 = list(store2.keys())
    if not keys2 or not gt_by_query:
        return 0.0

    correct, total = 0, 0
    for c1, entry1 in store1.items():
        if c1 not in gt_by_query:
            continue
        true_c2 = gt_by_query[c1]
        if true_c2 not in keys2:
            continue
        costs = [fused_match_cost(entry1, store2[c2], weights, **modality_flags) for c2 in keys2]
        pred_c2 = keys2[int(np.argmin(costs))]
        total += 1
        correct += int(pred_c2 == true_c2)

    return round(correct / total, 4) if total else 0.0


# =============================================================================
# ABLATION STUDY
# =============================================================================
ABLATION_CONFIGS = [
    ("reid_only",        dict(use_reid=True, use_color=False, use_face=False)),
    ("reid_plus_color",  dict(use_reid=True, use_color=True,  use_face=False)),
    ("reid_plus_face",   dict(use_reid=True, use_color=False, use_face=True)),
    ("reid_color_face",  dict(use_reid=True, use_color=True,  use_face=True)),
]


def run_ablation(store1, store2, gt_pairs, weights) -> list:
    results = []
    for name, flags in ABLATION_CONFIGS:
        rows = threshold_sweep(store1, store2, gt_pairs, weights, **flags)
        best = best_f1_row(rows)
        r1   = rank1_accuracy(store1, store2, gt_pairs, weights, **flags)
        results.append({
            "config": name,
            "best_threshold": best.get("threshold"),
            "precision": best.get("precision"),
            "recall": best.get("recall"),
            "f1": best.get("f1"),
            "rank1_accuracy": r1,
        })
    return results


# =============================================================================
# WEIGHT GRID SEARCH  (alpha/beta/gamma tuning on a validation split)
# =============================================================================
def grid_search_weights(store1, store2, gt_pairs, step=0.1) -> dict:
    """
    Small grid search over (reid, color, face) weights that sum to 1.0,
    maximising F1 at the best threshold for each combination.
    Run this on a VALIDATION split, then evaluate the chosen weights on a
    separate held-out TEST split for the numbers you actually report.
    """
    best = {"f1": -1.0}
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for reid_w in grid:
        for color_w in grid:
            face_w = 1.0 - reid_w - color_w
            if face_w < -1e-9 or face_w > 1.0 + 1e-9:
                continue
            face_w = max(0.0, face_w)
            weights = {"reid": round(reid_w, 2), "color": round(color_w, 2), "face": round(face_w, 2)}
            rows = threshold_sweep(store1, store2, gt_pairs, weights)
            best_row = best_f1_row(rows)
            if best_row.get("f1", -1) > best["f1"]:
                best = {**best_row, "weights": weights, "f1": best_row.get("f1", -1)}
    return best


# =============================================================================
# CSV OUTPUT
# =============================================================================
def write_csv(rows: list, path: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] Wrote {path}")


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Evaluate fused cross-camera matching")
    ap.add_argument("--session", required=True, help="Path to session_export_*.json")
    ap.add_argument("--ground_truth", required=True, help="Path to ground_truth.json")
    ap.add_argument("--weights", default=None,
                     help='Optional JSON string, e.g. \'{"reid":0.7,"color":0.15,"face":0.15}\'')
    ap.add_argument("--grid_search", action="store_true",
                     help="Run weight grid search instead of using fixed weights")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    store1, store2 = load_session(args.session)
    gt_pairs        = load_ground_truth(args.ground_truth)
    weights         = json.loads(args.weights) if args.weights else {"reid": 0.70, "color": 0.15, "face": 0.15}

    print(f"\nLoaded session: {len(store1)} cam1 tracks, {len(store2)} cam2 tracks")
    print(f"Ground truth matches: {len(gt_pairs)}")

    if args.grid_search:
        print("\nRunning weight grid search (this reports the VALIDATION-split result — "
              "re-evaluate the chosen weights on a separate held-out test split before "
              "reporting final numbers in the paper)...")
        best = grid_search_weights(store1, store2, gt_pairs)
        print(f"Best weights found: {best.get('weights')} → F1={best.get('f1')} "
              f"@ threshold={best.get('threshold')}")
        weights = best.get("weights", weights)

    print(f"\nUsing fusion weights: {weights}\n")

    print("── Threshold sweep (full fusion: reid+color+face) ──")
    sweep_rows = threshold_sweep(store1, store2, gt_pairs, weights)
    for r in sweep_rows:
        print(f"  thr={r['threshold']:.2f}  P={r['precision']:.3f}  "
              f"R={r['recall']:.3f}  F1={r['f1']:.3f}  (TP={r['tp']} FP={r['fp']} FN={r['fn']})")
    write_csv(sweep_rows, os.path.join(args.out_dir, "threshold_sweep.csv"))

    print("\n── Ablation study ──")
    ablation_rows = run_ablation(store1, store2, gt_pairs, weights)
    for r in ablation_rows:
        print(f"  {r['config']:<16} best_thr={r['best_threshold']}  "
              f"P={r['precision']}  R={r['recall']}  F1={r['f1']}  Rank1={r['rank1_accuracy']}")
    write_csv(ablation_rows, os.path.join(args.out_dir, "ablation_study.csv"))

    print("\nDone. CSV files are in", args.out_dir)


if __name__ == "__main__":
    main()