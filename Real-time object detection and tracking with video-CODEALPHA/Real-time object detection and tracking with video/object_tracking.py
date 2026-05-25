import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort

# Load YOLO model
model = YOLO("yolov8n.pt")

# Initialize tracker
tracker = Sort()

# Open video
cap = cv2.VideoCapture("test_video.mp4")

if not cap.isOpened():
    print("Cannot open video")
    exit()

# Create resizable window
cv2.namedWindow(
    "Object Detection and Tracking",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Object Detection and Tracking",
    1200,
    700
)

while True:
    success, frame = cap.read()

    if not success:
        print("Video finished")
        break

    # Resize frame for clearer display
    frame = cv2.resize(frame, (1280, 720))

    # Run YOLO detection
    results = model(frame)

    detections = []

    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu().numpy())

            # Better confidence threshold
            if confidence > 0.6:
                detections.append(
                    [x1, y1, x2, y2, confidence]
                )

    if len(detections) > 0:
        detections = np.array(detections)
    else:
        detections = np.empty((0, 5))

    # Track objects
    tracked_objects = tracker.update(detections)

    # Draw boxes
    for obj in tracked_objects:
        x1, y1, x2, y2, track_id = map(int, obj)

        # Thick rectangle
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        # Better label background
        cv2.rectangle(
            frame,
            (x1, y1 - 35),
            (x1 + 120, y1),
            (0, 255, 0),
            -1
        )

        # Large clear text
        cv2.putText(
            frame,
            f"ID: {track_id}",
            (x1 + 5, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )

    cv2.imshow(
        "Object Detection and Tracking",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()