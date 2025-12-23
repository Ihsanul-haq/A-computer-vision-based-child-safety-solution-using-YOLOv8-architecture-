# Child Safety Monitoring System Using Computer Vision

## Overview
Child safety remains a major concern in homes, schools, and public spaces, especially in environments containing restricted or high-risk areas such as swimming pools, staircases, electrical sockets, sharp objects, or locations where harmful substances are stored. Traditional safety measures like physical barriers and supervision are often insufficient to prevent accidents.

This project presents a **real-time computer vision–based child safety monitoring system** that detects the presence of children in restricted zones and immediately alerts guardians, caregivers, or authorities. The system provides a proactive approach to accident prevention using modern deep learning techniques.

---

## Key Features
- Real-time child detection using **YOLOv8**
- Distance estimation between children and nearby hazards
- Automatic alarm triggering when a child enters a dangerous zone
- High accuracy and fast response suitable for real-world use
- Scalable and adaptable to multiple environments
- Uses readily available hardware such as standard cameras

---

## Technologies Used
- **YOLOv8 (You Only Look Once v8)**
- **Python**
- **OpenCV**
- **Euclidean Distance Formula** for proximity calculation
- Custom dataset with over **30,000 labeled images**
- Alarm and alert notification mechanism

---

## Dataset
A custom dataset containing more than **30,000 annotated images** across **eight categories** was used for training and validation. The dataset enables accurate detection of children and surrounding hazards under diverse environmental conditions.

---

## System Workflow
1. Capture real-time video input from a camera.
2. Detect children and potential hazards using YOLOv8.
3. Calculate the Euclidean distance between detected children and hazards.
4. Assess risk based on predefined proximity thresholds.
5. Trigger an alarm or alert when a dangerous situation is detected.

---

## Performance
- Achieved **90% mean Average Precision (mAP)**
- High accuracy in detecting critical proximity scenarios
- Low latency with real-time processing
- Effective performance across different environments

---

## Applications
- Home safety monitoring
- School and daycare surveillance
- Public areas such as parks, malls, and swimming pools
- Accident prevention in restricted or hazardous environments

---

## Conclusion
This project delivers an effective, scalable, and affordable **child safety monitoring solution**
