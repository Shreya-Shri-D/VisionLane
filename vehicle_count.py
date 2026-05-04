import argparse
import csv
import os

import cv2
import numpy as np

from tracker import EuclideanDistTracker


COCO_TO_VEHICLE = {
    2: "car",
    3: "motorbike",
    5: "bus",
    7: "truck",
}


def find_center(x, y, w, h):
    return x + w // 2, y + h // 2


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv3 traffic vehicle counting")
    parser.add_argument("--input", default="test.mp4", help="Input video file")
    parser.add_argument("--cfg", default="yolov3-320.cfg", help="YOLO cfg path")
    parser.add_argument("--weights", default="yolov3-320.weights", help="YOLO weights path")
    parser.add_argument("--names", default="coco.names", help="Class names file path")
    parser.add_argument("--output-csv", default="vehicle_count.csv", help="Output CSV path")
    parser.add_argument("--input-size", type=int, default=320, help="Network input size")
    parser.add_argument("--conf-thresh", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--nms-thresh", type=float, default=0.4, help="NMS threshold")
    parser.add_argument("--line-position", type=int, default=225, help="Middle line y position")
    parser.add_argument("--line-offset", type=int, default=15, help="Crossing line offset")
    parser.add_argument("--scale", type=float, default=0.5, help="Frame resize scale")
    parser.add_argument("--max-distance", type=int, default=35, help="Tracker max match distance")
    parser.add_argument("--max-missed", type=int, default=12, help="Tracker max missed frames")
    parser.add_argument("--show", action="store_true", help="Display live output window")
    return parser.parse_args()


def validate_files(args):
    required = [args.input, args.cfg, args.weights, args.names]
    for path in required:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")


def process_detections(outputs, frame, required_class_ids, conf_thresh, nms_thresh):
    height, width = frame.shape[:2]
    boxes = []
    coco_class_ids = []
    confidence_scores = []

    for output in outputs:
        for det in output:
            scores = det[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if class_id in required_class_ids and confidence > conf_thresh:
                w, h = int(det[2] * width), int(det[3] * height)
                x = int((det[0] * width) - w / 2)
                y = int((det[1] * height) - h / 2)
                boxes.append([x, y, w, h])
                coco_class_ids.append(class_id)
                confidence_scores.append(confidence)

    detections = []
    if boxes:
        indices = cv2.dnn.NMSBoxes(boxes, confidence_scores, conf_thresh, nms_thresh)
        if len(indices) > 0:
            for idx in indices.flatten():
                x, y, w, h = boxes[idx]
                class_id = coco_class_ids[idx]
                local_class_idx = required_class_ids.index(class_id)
                detections.append([x, y, w, h, local_class_idx, confidence_scores[idx]])

    return detections


def draw_overlay(frame, detections, tracked_boxes, class_labels, up_count, down_count, line_y, line_offset):
    # Stable colors by vehicle class.
    class_colors = {
        "car": (76, 153, 0),
        "motorbike": (0, 153, 255),
        "bus": (153, 51, 255),
        "truck": (0, 102, 204),
    }

    for x, y, w, h, local_class_idx, confidence in detections:
        label = class_labels[local_class_idx]
        color = class_colors[label]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            f"{label.upper()} {int(confidence * 100)}%",
            (x, max(0, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    # Draw track IDs.
    for x, y, w, h, object_id, local_class_idx in tracked_boxes:
        label = class_labels[local_class_idx]
        cv2.putText(
            frame,
            f"ID {object_id}",
            (x, y + h + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            class_colors[label],
            1,
        )

    ih, iw = frame.shape[:2]
    cv2.line(frame, (0, line_y), (iw, line_y), (255, 0, 255), 2)
    cv2.line(frame, (0, line_y - line_offset), (iw, line_y - line_offset), (0, 0, 255), 1)
    cv2.line(frame, (0, line_y + line_offset), (iw, line_y + line_offset), (0, 0, 255), 1)

    up_txt = "Up   " + "  ".join([f"{class_labels[i].title()}: {up_count[i]}" for i in range(len(class_labels))])
    down_txt = "Down " + "  ".join([f"{class_labels[i].title()}: {down_count[i]}" for i in range(len(class_labels))])
    cv2.putText(frame, up_txt, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.putText(frame, down_txt, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)


def main():
    args = parse_args()
    validate_files(args)

    class_names = open(args.names, encoding="utf-8").read().strip().split("\n")
    required_class_ids = sorted(COCO_TO_VEHICLE.keys())
    class_labels = [COCO_TO_VEHICLE[cid] for cid in required_class_ids]

    up_count = [0] * len(required_class_ids)
    down_count = [0] * len(required_class_ids)
    track_state = {}

    tracker = EuclideanDistTracker(
        max_distance=args.max_distance,
        max_disappeared=args.max_missed,
    )

    net = cv2.dnn.readNetFromDarknet(args.cfg, args.weights)
    layer_names = net.getLayerNames()
    output_names = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    line_y = args.line_position
    line_offset = args.line_offset

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            if args.scale != 1.0:
                frame = cv2.resize(frame, (0, 0), None, args.scale, args.scale)

            blob = cv2.dnn.blobFromImage(
                frame,
                1 / 255,
                (args.input_size, args.input_size),
                [0, 0, 0],
                1,
                crop=False,
            )
            net.setInput(blob)
            outputs = net.forward(output_names)

            detections = process_detections(
                outputs,
                frame,
                required_class_ids,
                args.conf_thresh,
                args.nms_thresh,
            )

            # Tracker takes [x, y, w, h, local_class_idx].
            tracked_boxes = tracker.update([d[:5] for d in detections])

            for x, y, w, h, object_id, local_class_idx in tracked_boxes:
                _, center_y = find_center(x, y, w, h)
                state = track_state.get(object_id, {"prev_y": center_y, "counted": False})
                prev_y = state["prev_y"]

                if not state["counted"]:
                    crossed_up = prev_y > (line_y + line_offset) and center_y < (line_y - line_offset)
                    crossed_down = prev_y < (line_y - line_offset) and center_y > (line_y + line_offset)

                    if crossed_up:
                        up_count[local_class_idx] += 1
                        state["counted"] = True
                    elif crossed_down:
                        down_count[local_class_idx] += 1
                        state["counted"] = True

                state["prev_y"] = center_y
                track_state[object_id] = state

            draw_overlay(
                frame,
                detections,
                tracked_boxes,
                class_labels,
                up_count,
                down_count,
                line_y,
                line_offset,
            )

            if args.show:
                cv2.imshow("Vehicle Count Output", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["direction"] + [label.title() for label in class_labels])
        writer.writerow(["up"] + up_count)
        writer.writerow(["down"] + down_count)

    print(f"Saved counts to: {args.output_csv}")
    print(f"Model classes loaded from: {args.names} ({len(class_names)} classes)")


if __name__ == "__main__":
    main()
