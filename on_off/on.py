#!/usr/bin/python3

import cv2
import mediapipe as mp
import serial
import time
import numpy as np

# MediaPipe Tasks imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Configuration ---
SERIAL_PORT = '/dev/ttyUSB0'  
BAUD_RATE = 9600
SERIAL_ENABLED = True 
MODEL_PATH = 'on_off.task'

# --- Initialize Serial ---
ser = None
if SERIAL_ENABLED:
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"Serial port {SERIAL_PORT} connected.")
    except Exception as e:
        print(f"Error connecting to serial port: {e}")
        SERIAL_ENABLED = False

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

# --- Function to Detect Finger States ---
def get_fingers_state(landmarks):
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
            
    return fingers # [Thumb, Index, Middle, Ring, Pinky]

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
        
        finger_label = "None"
        
        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                draw_landmarks_manual(image, hand_landmarks)
                
                fingers_state = get_fingers_state(hand_landmarks)
                # fingers_state order: [Thumb, Index, Middle, Ring, Pinky]
                
                current_signal = None
                # Mapping: Index->1, Middle->2, Ring->3, Pinky->4, Thumb->5
                if fingers_state == [0, 1, 0, 0, 0]:
                    current_signal = "1"
                    finger_label = "Telunjuk"
                elif fingers_state == [0, 0, 1, 0, 0]:
                    current_signal = "2"
                    finger_label = "Tengah"
                elif fingers_state == [0, 0, 0, 1, 0]:
                    current_signal = "3"
                    finger_label = "Manis"
                elif fingers_state == [0, 0, 0, 0, 1]:
                    current_signal = "4"
                    finger_label = "Kelingking"
                elif fingers_state == [1, 0, 0, 0, 0]:
                    current_signal = "5"
                    finger_label = "Jempol"
                
                # Logic Serial Send
                if current_signal and last_state != current_signal:
                    print(f"Mengirim: {current_signal} ({finger_label})")
                    if SERIAL_ENABLED and ser:
                        ser.write(current_signal.encode() + b"\n")
                    last_state = current_signal
        
        # Display feedback on screen
        cv2.putText(image, f"Finger: {finger_label}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(image, f"Last Serial: {last_state}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Hand Gesture Detection (Tasks)', image)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error during execution: {e}")
finally:
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
    print("Program selesai.")
