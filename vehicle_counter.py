import cv2
from ultralytics import YOLO

# Configuration
INPUT_VIDEO = "traffic.mp4"
OUTPUT_VIDEO = "output.mp4"
MODEL_PATH = "yolov8n.pt"
CONFIDENCE = 0.4
MIN_FRAMES = 5  # Frames a tracked vehicle must persist before being counted
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO IDs: car, motorcycle, bus, truck


def main():
    model = YOLO(MODEL_PATH)

    video = cv2.VideoCapture(INPUT_VIDEO)
    if not video.isOpened():
        raise FileNotFoundError(f"Could not open {INPUT_VIDEO}")

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS) or 30

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
    seen_frames = {}  # track_id -> frames observed
    counted_ids = set()
    frame_number = 0

    while True:
        success, frame = video.read()
        if not success:
            break

        frame_number += 1
        results = model.track(
            frame,
            persist=True,
            classes=VEHICLE_CLASSES,
            conf=CONFIDENCE,
            verbose=False,
        )

        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            for box in boxes:
                if box.id is None:
                    continue

                track_id = int(box.id[0])
                class_id = int(box.cls[0])
                label = model.names[class_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                # Count each ID once after MIN_FRAMES to filter brief false positives
                if track_id not in counted_ids:
                    seen_frames[track_id] = seen_frames.get(track_id, 0) + 1
                    if seen_frames[track_id] >= MIN_FRAMES and label in counts:
                        counted_ids.add(track_id)
                        counts[label] += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text = f"ID:{track_id} {label} {conf:.2f}"
                cv2.putText(
                    frame,
                    text,
                    (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

        # Draw live count overlay
        cv2.rectangle(frame, (5, 5), (215, 160), (0, 0, 0), -1)
        total = sum(counts.values())
        cv2.putText(
            frame,
            f"Total: {total}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        y_pos = 58
        for vehicle_name, vehicle_count in counts.items():
            cv2.putText(
                frame,
                f"{vehicle_name}: {vehicle_count}",
                (15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            y_pos += 28

        writer.write(frame)
        if frame_number % 50 == 0:
            print(f"Processed {frame_number} frames | Total counted: {total}")

    video.release()
    writer.release()

    print(f"\nSaved output to {OUTPUT_VIDEO}")
    print("Final counts:", counts)
    print("Total vehicles counted:", sum(counts.values()))


if __name__ == "__main__":
    main()
