import cv2
from ultralytics import YOLO

# 1. Load pre-trained YOLOv8 nano model
model = YOLO("yolov8n.pt")

# 2. Open the input video and read its size and speed
cap = cv2.VideoCapture("traffic.mp4")
assert cap.isOpened(), "Could not open traffic.mp4 - check the filename!"

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30

# 3. Create the output video file
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))

# 4. Counting setup (horizontal line placed 65% down from the top)
line_y = int(height * 0.65)
vehicle_classes = [2, 3, 5, 7]  # 2=car, 3=motorcycle, 5=bus, 7=truck
counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
prev_y = {}
counted_ids = set()

# 5. Process the video frame by frame
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect + track vehicles (persist=True keeps IDs across frames)
    results = model.track(
        frame, persist=True, classes=vehicle_classes, conf=0.4, verbose=False
    )

    # Draw the yellow horizontal counting line
    cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 3)

    boxes = results[0].boxes
    if boxes is not None and boxes.id is not None:
        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        coords_list = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist()

        for track_id, cls_id, coords, conf in zip(track_ids, class_ids, coords_list, confs):
            x1, y1, x2, y2 = [int(v) for v in coords]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            label = model.names[cls_id]

            # Count once when a vehicle's center crosses the line (either direction)
            if track_id in prev_y and track_id not in counted_ids:
                crossed_down = prev_y[track_id] < line_y <= cy
                crossed_up = prev_y[track_id] > line_y >= cy
                if (crossed_down or crossed_up) and label in counts:
                    counted_ids.add(track_id)
                    counts[label] += 1
            prev_y[track_id] = cy

            # Draw box, center dot, and ID/label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"ID:{track_id} {label} {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

    # Draw dark background box + live vehicle counts in top-left corner
    cv2.rectangle(frame, (5, 5), (215, 155), (0, 0, 0), -1)
    y_offset = 30
    cv2.putText(
        frame, f"Total: {sum(counts.values())}", (15, y_offset),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
    )
    for name, count in counts.items():
        y_offset += 28
        cv2.putText(
            frame, f"{name}: {count}", (15, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
        )

    out.write(frame)

cap.release()
out.release()

print("Done! Final vehicle counts:")
print(counts)
print("Total vehicles counted:", sum(counts.values()))
