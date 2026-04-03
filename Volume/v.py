#!/usr/bin/python3

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import subprocess
import math
import os

def set_volume(percentage):
    """Sets the system volume using amixer on Linux."""
    subprocess.run(["amixer", "sset", "Master", f"{percentage}%"], capture_output=True)

# Path to the downloaded model
MODEL_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file {MODEL_PATH} not found.")
    exit()

# Initialize MediaPipe Hand Landmarker (New Tasks API)
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Callback for asynchronous results (optional for simplicity, but we'll use live_stream mode for best performance)
# For simplicity in this script, we'll use VIDEO mode (processing one image at a time synchronously)
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    running_mode=VisionRunningMode.VIDEO
)

detector = HandLandmarker.create_from_options(options)

# Hand connections for manual drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

def draw_landmarks(image, landmarks):
    h, w, _ = image.shape
    # Draw connections
    for connection in HAND_CONNECTIONS:
        p1 = landmarks[connection[0]]
        p2 = landmarks[connection[1]]
        x1, y1 = int(p1.x * w), int(p1.y * h)
        x2, y2 = int(p2.x * w), int(p2.y * h)
        cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Draw joints
    for landmark in landmarks:
        x, y = int(landmark.x * w), int(landmark.y * h)
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Program running. Press 'q' to quit.")

frame_timestamp_ms = 0

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    
    # Process the image (synchronous in VIDEO mode)
    results = detector.detect_for_video(mp_image, frame_timestamp_ms)
    frame_timestamp_ms += 33 # Assume approx 30 FPS

    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            # Draw landmarks manually
            draw_landmarks(image, hand_landmarks)

            # Extract Thumb (4) and Index (8) tip coordinates
            h, w, c = image.shape
            
            # Thumb Tip (index 4)
            p4 = hand_landmarks[4]
            x4, y4 = int(p4.x * w), int(p4.y * h)
            
            # Index Tip (index 8)
            p8 = hand_landmarks[8]
            x8, y8 = int(p8.x * w), int(p8.y * h)

            # Draw circles on thumb and index tip
            cv2.circle(image, (x4, y4), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(image, (x8, y8), 10, (255, 0, 255), cv2.FILLED)
            # Draw a line between them
            cv2.line(image, (x4, y4), (x8, y8), (255, 0, 255), 3)

            # Calculate the Euclidean distance between tips
            distance = math.hypot(x8 - x4, y8 - y4)

            # Map distance (approx 20 to 200 pixels depending on distance from camera) to volume percentage (0 to 100)
            vol = np.interp(distance, [20, 200], [0, 100])
            
            # Apply volume change
            set_volume(int(vol))

            # Display volume level on screen
            cv2.putText(image, f'Volume: {int(vol)}%', (40, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 3)

    # Show result
    cv2.imshow('Hand Gesture Volume Control', image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
