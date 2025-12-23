import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ----------------------------
# Helper functions
# ----------------------------
def box_center(box):
    """Calculate the center of a bounding box."""
    x1, y1, x2, y2 = box
    return (x1 + x2) // 2, (y1 + y2) // 2

def euclidean_distance(pt1, pt2):
    """Calculate Euclidean distance between two points."""
    return np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)

# ----------------------------
# Parameters
# ----------------------------
model_path = 'D:/FINAL YEAR PROJECT/MODELS/MAIN MODEL/Model_train/best.pt'
image_path = 'D:/FINAL YEAR PROJECT/Test_1/WhatsApp Image 2025-05-29 at 22.58.03.jpeg'

# Define class IDs
BABY_CLASS_ID = 0
HAZARD_CLASSES = {1: 'Pool', 2: 'Broken_glass', 3: 'Knife', 4: 'Stairs', 5: 'Socket', 6: 'Drug', 7: 'Reptile'}
CRITICAL_DISTANCE = 700  # Pixels

# ----------------------------
# Load the YOLOv8 model and image
# ----------------------------
model = YOLO(model_path)
image = cv2.imread(image_path)

# ----------------------------
# Run inference on the image
# ----------------------------
results = model(image, conf=0.2)

# Initialize detected objects
baby_box = None
hazards = []  # Store multiple hazards

# ----------------------------
# Process detections
# ----------------------------
for box in results[0].boxes:
    cls = int(box.cls.item())  # Get class ID
    coords = box.xyxy.cpu().numpy()[0]
    x1, y1, x2, y2 = map(int, coords)

    if cls == BABY_CLASS_ID:
        baby_box = (x1, y1, x2, y2)
    elif cls in HAZARD_CLASSES:
        hazards.append((cls, (x1, y1, x2, y2)))  # Store class and box

# ----------------------------
# Check distance to all hazards
# ----------------------------
if baby_box and hazards:
    baby_center = box_center(baby_box)

    for cls, hazard_box in hazards:
        hazard_center = box_center(hazard_box)
        distance = euclidean_distance(baby_center, hazard_center)

        print(f"Distance between baby and {HAZARD_CLASSES[cls]}: {distance:.2f} pixels")

        # Draw bounding boxes
        cv2.rectangle(image, (baby_box[0], baby_box[1]), (baby_box[2], baby_box[3]), (255, 0, 0), 2)  # Blue for baby
        cv2.rectangle(image, (hazard_box[0], hazard_box[1]), (hazard_box[2], hazard_box[3]), (0, 255, 0), 2)  # Green for hazard

        # Display warning
        if distance < CRITICAL_DISTANCE:
            cv2.putText(image, f"WARNING: Baby too close to {HAZARD_CLASSES[cls]}!", (50, 50 + 30 * cls),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            cv2.putText(image, "Safe", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
else:
    print("Either baby or hazards were not detected in the image.")

# ----------------------------
# Display the annotated image
# ----------------------------
plt.figure(figsize=(10, 8))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title("Detection Result")
plt.show()
