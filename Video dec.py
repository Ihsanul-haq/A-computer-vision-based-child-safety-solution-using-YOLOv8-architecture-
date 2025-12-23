import cv2
import numpy as np
from ultralytics import YOLO

# ----------------------------
# Helper functions
# ----------------------------
def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2

def euclidean_distance(pt1, pt2):
    return np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)

# ----------------------------
# Parameters
# ----------------------------
model_path = 'D:/FINAL YEAR PROJECT/MODELS/MAIN MODEL/Model_train/best.pt'
video_path = 'D:/FINAL YEAR PROJECT/Test_1/WhatsApp Video 2025-05-29 at 22.54.55.mp4'  # or use 0 for webcam
output_path = 'D:/FINAL YEAR PROJECT/PREDICTED/output7.mp4'     # Output video path
CRITICAL_DISTANCE = 300
BABY_CLASS_ID = 0
HAZARD_CLASSES = {1: 'Pool', 2: 'Broken_glass', 3: 'Knife', 4: 'Stairs', 5: 'Socket', 6: 'Drug', 7: 'Reptile'}

# ----------------------------
# Load model and video
# ----------------------------
model = YOLO(model_path)
cap = cv2.VideoCapture(video_path)

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Define video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use 'XVID' for .avi
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# ----------------------------
# Frame-by-frame processing
# ----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    results = model(frame, conf=0.15)
    baby_box = None
    hazards = []

    # Process each detection
    for box in results[0].boxes:
        cls = int(box.cls.item())
        coords = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, coords)

        if cls == BABY_CLASS_ID:
            baby_box = (x1, y1, x2, y2)
        elif cls in HAZARD_CLASSES:
            hazards.append((cls, (x1, y1, x2, y2)))

    # Annotate frame
    if baby_box and hazards:
        baby_center = box_center(baby_box)
        for cls, hazard_box in hazards:
            hazard_center = box_center(hazard_box)
            distance = euclidean_distance(baby_center, hazard_center)

            cv2.rectangle(frame, (baby_box[0], baby_box[1]), (baby_box[2], baby_box[3]), (255, 0, 0), 2)
            cv2.rectangle(frame, (hazard_box[0], hazard_box[1]), (hazard_box[2], hazard_box[3]), (0, 255, 0), 2)

            if distance < CRITICAL_DISTANCE:
                cv2.putText(frame, f"WARNING: Baby near {HAZARD_CLASSES[cls]}!", (50, 50 + 30 * cls),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Safe", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No baby or hazard detected", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Display and save result
    cv2.imshow("Baby Hazard Detection", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------------------
# Release resources
# ----------------------------
cap.release()
out.release()
cv2.destroyAllWindows()
