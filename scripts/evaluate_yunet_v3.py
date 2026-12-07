"""
DeepGuard AI - Optimized YuNet vs. manual V3 annotation evaluation.

Reuses one YuNet detector per confidence threshold and changes its input size
for each frame. Reads only; does not modify images, XML annotations, manifests,
or the YuNet model.
"""

import argparse
import csv
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

THRESHOLDS = (0.80, 0.85, 0.90)
NMS_THRESHOLD = 0.30
TOP_K = 5000


def read_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name != "face":
            raise ValueError(f"{xml_path}: expected class 'face', found {name!r}")
        bb = obj.find("bndbox")
        # Convert Pascal VOC 1-based inclusive coordinates to 0-based xyxy.
        boxes.append([
            int(bb.findtext("xmin")) - 1,
            int(bb.findtext("ymin")) - 1,
            int(bb.findtext("xmax")),
            int(bb.findtext("ymax")),
        ])
    return width, height, boxes


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def greedy_match(gt_boxes, pred_boxes, iou_threshold):
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(pred_boxes):
            score = box_iou(gt, pred)
            if score >= iou_threshold:
                pairs.append((score, gi, pi))
    pairs.sort(reverse=True)
    used_gt, used_pred, matched_ious = set(), set(), []
    for score, gi, pi in pairs:
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi)
            used_pred.add(pi)
            matched_ious.append(score)
    tp = len(matched_ious)
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp, matched_ious


def create_detector(model_path, threshold):
    return cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (320, 320),
        float(threshold),
        NMS_THRESHOLD,
        TOP_K,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="outputs/yunet_v3_evaluation")
    args = parser.parse_args()

    dataset = Path(args.dataset).resolve()
    model_path = Path(args.model).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    manifest_path = dataset / "frame_manifest_v3.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing YuNet model: {model_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    if len(manifest) != 78:
        raise ValueError(f"Expected 78 manifest rows; found {len(manifest)}")

    # Validate all files and annotations before running inference.
    prepared = []
    for index, row in enumerate(manifest, start=1):
        image_path = dataset / row["image_path"]
        xml_path = dataset / row["annotation_path"]
        if not image_path.is_file() or not xml_path.is_file():
            raise FileNotFoundError(f"Missing image/XML for {row['frame_id']}")
        width, height, gt_boxes = read_voc(xml_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"OpenCV cannot read image: {image_path}")
        actual_h, actual_w = image.shape[:2]
        if (actual_w, actual_h) != (width, height):
            raise ValueError(f"{row['frame_id']}: image/XML dimension mismatch")
        prepared.append((row, image, gt_boxes, actual_w, actual_h))

    print(f"Preflight passed: {len(prepared)} frames.", flush=True)
    print(f"OpenCV {cv2.__version__}; thresholds={THRESHOLDS}; NMS={NMS_THRESHOLD}", flush=True)

    frame_results = []
    started = time.time()

    # Only three detector initializations; reuse each detector for all frames.
    for threshold in THRESHOLDS:
        detector = create_detector(model_path, threshold)
        print(f"\nStarting confidence threshold {threshold:.2f}", flush=True)

        for index, (row, image, gt_boxes, width, height) in enumerate(prepared, start=1):
            detector.setInputSize((width, height))
            _, faces = detector.detect(image)

            pred_boxes, confidences = [], []
            if faces is not None:
                for face in faces:
                    x, y, bw, bh = [float(v) for v in face[:4]]
                    x1, y1 = max(0.0, x), max(0.0, y)
                    x2, y2 = min(float(width), x + bw), min(float(height), y + bh)
                    if x2 > x1 and y2 > y1:
                        pred_boxes.append([x1, y1, x2, y2])
                        confidences.append(float(face[-1]))

            result = {
                "threshold": threshold,
                "frame_id": row["frame_id"],
                "split": row["split"],
                "label": row["label"],
                "source_group_id": row["source_group_id"],
                "gt_face_count": len(gt_boxes),
                "pred_face_count": len(pred_boxes),
                "mean_confidence": float(np.mean(confidences)) if confidences else "",
            }

            for iou_threshold in (0.30, 0.50):
                tp, fp, fn, matched = greedy_match(gt_boxes, pred_boxes, iou_threshold)
                suffix = f"{iou_threshold:.2f}"
                result[f"tp_iou_{suffix}"] = tp
                result[f"fp_iou_{suffix}"] = fp
                result[f"fn_iou_{suffix}"] = fn
                result[f"mean_matched_iou_{suffix}"] = (
                    float(np.mean(matched)) if matched else ""
                )
            frame_results.append(result)

            if index % 10 == 0 or index == len(prepared):
                elapsed = time.time() - started
                print(
                    f"  {threshold:.2f}: {index}/{len(prepared)} frames "
                    f"({elapsed:.1f}s elapsed)",
                    flush=True,
                )

        del detector

    frame_csv = output / "yunet_v3_per_frame_results.csv"
    with frame_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(frame_results[0].keys()))
        writer.writeheader()
        writer.writerows(frame_results)

    summary_rows = []
    presence_rows = []
    for threshold in THRESHOLDS:
        subset = [r for r in frame_results if r["threshold"] == threshold]

        for iou_threshold in (0.30, 0.50):
            suffix = f"{iou_threshold:.2f}"
            tp = sum(r[f"tp_iou_{suffix}"] for r in subset)
            fp = sum(r[f"fp_iou_{suffix}"] for r in subset)
            fn = sum(r[f"fn_iou_{suffix}"] for r in subset)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            summary_rows.append({
                "threshold": threshold, "iou_threshold": iou_threshold,
                "tp": tp, "fp": fp, "fn": fn,
                "precision": precision, "recall": recall, "f1": f1,
            })

        positives = [r for r in subset if r["gt_face_count"] > 0]
        negatives = [r for r in subset if r["gt_face_count"] == 0]
        p_tp = sum(r["pred_face_count"] > 0 for r in positives)
        p_fn = len(positives) - p_tp
        p_tn = sum(r["pred_face_count"] == 0 for r in negatives)
        p_fp = len(negatives) - p_tn
        presence_rows.append({
            "threshold": threshold,
            "face_present_frames": len(positives),
            "no_face_frames": len(negatives),
            "presence_tp": p_tp, "presence_fp": p_fp,
            "presence_tn": p_tn, "presence_fn": p_fn,
            "presence_precision": p_tp / (p_tp + p_fp) if p_tp + p_fp else 0.0,
            "presence_recall": p_tp / (p_tp + p_fn) if p_tp + p_fn else 0.0,
            "no_face_false_detection_rate": p_fp / len(negatives) if negatives else 0.0,
        })

    summary_csv = output / "yunet_v3_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    presence_csv = output / "yunet_v3_presence_results.csv"
    with presence_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(presence_rows[0].keys()))
        writer.writeheader()
        writer.writerows(presence_rows)

    report = {
        "opencv_version": cv2.__version__,
        "model_path": str(model_path),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "nms_threshold": NMS_THRESHOLD,
        "confidence_thresholds": list(THRESHOLDS),
        "frames_evaluated": len(manifest),
        "inference_calls": len(manifest) * len(THRESHOLDS),
        "detector_initializations": len(THRESHOLDS),
        "elapsed_seconds": round(time.time() - started, 2),
        "ground_truth_face_boxes": sum(len(item[2]) for item in prepared),
        "note": "Evaluation only; source frames, annotations, manifests and model were not modified.",
        "outputs": [frame_csv.name, summary_csv.name, presence_csv.name],
    }
    (output / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nEvaluation completed successfully.", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
