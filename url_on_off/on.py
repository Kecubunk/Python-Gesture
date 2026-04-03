#!/usr/bin/python3

import cv2
import mediapipe as mp
import time
import numpy as np
import requests

# MediaPipe Tasks imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Configuration ---
MODEL_PATH = 'hand_landmarker.task'
IP_FILE = 'ip'

# --- Read IP address ---
try:
    with open(IP_FILE, 'r') as f:
        DEVICE_IP = f.read().strip()
    print(f"Target IP: {DEVICE_IP}")
except Exception as e:
    print(f"Error reading IP file: {e}")
    DEVICE_IP = None

# --- Initialize MediaPipe Tasks Hand Landmarker ---
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# --- Helper function for drawing (since mp.solutions is missing) ---
def draw_landmarks_manual(image, hand_landmarks):
    # hand_landmarks is a list of Landmark objects
    h, w, _ = image.shape
    points = []
    for lm in hand_landmarks:
        px, py = int(lm.x * w), int(lm.y * h)
        points.append((px, py))
        cv2.circle(image, (px, py), 4, (0, 255, 0), -1)
    
    # Simple connections for visual feedback
    connections = [
        (0,1), (1,2), (2,3), (3,4),       # Thumb
        (0,5), (5,6), (6,7), (7,8),       # Index
        (5,9), (9,10), (10,11), (11,12),   # Middle
        (9,13), (13,14), (14,15), (15,16), # Ring
        (13,17), (0,17), (17,18), (18,19), (19,20) # Pinky
    ]
    for start, end in connections:
        cv2.line(image, points[start], points[end], (255, 0, 0), 1)

# --- Function to Count Fingers (Simplified) ---
def count_fingers(landmarks):
    # landmarks: list of Landmark objects (0 to 20)
    # Tip IDs: 4 (Thumb), 8 (Index), 12 (Middle), 16 (Ring), 20 (Pinky)
    fingers = []
    
    # Thumb (Comparison depends on left/right hand, but simplified here)
    if landmarks[4].x < landmarks[3].x:
        fingers.append(1)
    else:
        fingers.append(0)
        
    # Other 4 fingers
    for tip_id in [8, 12, 16, 20]:
        # If tip Y is less than PIP joint Y (smaller Y is higher in image)
        if landmarks[tip_id].y < landmarks[tip_id - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
            
    return fingers.count(1)

# --- Main Program Loop ---
cap = cv2.VideoCapture(0)
last_state = None

print("Program berjalan (MediaPipe Tasks). Tekan 'q' untuk berhenti.")

try:
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Gagal mengambil gambar dari webcam.")
            break

        # Flip and convert to RGB
        image = cv2.flip(image, 1)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert OpenCV image to MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        
        # Detect landmarks
        detection_result = detector.detect(mp_image)
        
        finger_count = -1
        
        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                draw_landmarks_manual(image, hand_landmarks)
                
                finger_count = count_fingers(hand_landmarks)
                
                # Logic Send GET Request
                if DEVICE_IP:
                    url = f"http://{DEVICE_IP}/cm?cmnd=Power%20TOGGLE"
                    
                    if finger_count == 5 and last_state != "FIVE":
                        print(f"send : {DEVICE_IP} (5 jari)")
                        try:
                            requests.get(url, timeout=2)
                        except Exception as e:
                            print(f"Error mengirim request: {e}")
                        last_state = "FIVE"
                    elif finger_count == 0 and last_state != "FIST":
                        print(f"send : {DEVICE_IP} (Tangan Terkepal)")
                        try:
                            requests.get(url, timeout=2)
                        except Exception as e:
                            print(f"Error mengirim request: {e}")
                        last_state = "FIST"
                    elif finger_count not in [0, 5]:
                        last_state = "OTHER"
                else:
                    # If IP file read failed, still update finger_count for display
                    if finger_count == 5:
                        last_state = "FIVE"
                    elif finger_count == 0:
                        last_state = "FIST"
                    elif finger_count not in [0, 5]:
                        last_state = "OTHER"
        else:
            last_state = "NONE"
        
        # Display feedback on screen
        cv2.putText(image, f"Fingers: {finger_count if finger_count >= 0 else 'N/A'}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(image, f"State: {last_state}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(image, f"Send: {DEVICE_IP if DEVICE_IP else 'N/A'}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Hand Gesture Detection (Tasks)', image)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error during execution: {e}")
finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Program selesai.")
