from ultralytics import YOLO
import cv2
import os

# Correct video path format
video_path = r"D:/FINAL YEAR PROJECT/Test_1/WhatsApp Video 2025-03-01 at 23.48.03.mp4"

# Check if the video file exists
if not os.path.exists(video_path):
    print(f"Error: Video file not found at {video_path}")
    exit()

# Load YOLO model
model = YOLO(r"D:/FINAL YEAR PROJECT/MODELS/MAIN MODEL/Model_train/best.pt")

# Open the videopt
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video file.")
    exit()

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Define output path
output_path = r"D:/FINAL YEAR PROJECT/Test/122.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# Process the video
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, stream=True)

    for result in results:
        detected_frame = result.plot()

    out.write(detected_frame)
    cv2.imshow("YOLOv8 Video Detection", detected_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Processed video saved at: {output_path}")