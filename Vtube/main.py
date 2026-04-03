#!/usr/bin/python3

import cv2
import mediapipe as mp
import numpy as np
import pyaudio
import webview
import threading
import time
import os
import json
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Face Tracking Class ---
class FaceTracker:
    def __init__(self):
        model_path = 'face_landmarker.task'
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1
        )
        try:
            self.detector = vision.FaceLandmarker.create_from_options(options)
            print("Face Landmarker initialized.")
        except Exception as e:
            print(f"Error: {e}")
            self.detector = None

        self.cap = cv2.VideoCapture(0)
        self.params = {
            "mouthOpen": 0.0,
            "eyeBlinkL": 1.0,
            "eyeBlinkR": 1.0,
            "eyeX": 0.0,
            "eyeY": 0.0,
            "headX": 0.0, # Angle X (Yaw)
            "headY": 0.0, # Angle Y (Pitch)
            "headZ": 0.0  # Angle Z (Roll)
        }

    def get_euler_angles(self, matrix):
        # Extract Euler angles from 4x4 transformation matrix
        # MediaPipe matrix is in column-major order or row-major? 
        # Usually it's a standard rotation matrix in the top-left 3x3.
        
        # We'll use a simplified decomposition for head pose
        # Sy = sqrt(R00*R00 + R10*R10)
        r = matrix[:3, :3]
        sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
        singular = sy < 1e-6

        if not singular:
            x = math.atan2(r[2, 1], r[2, 2])
            y = math.atan2(-r[2, 0], sy)
            z = math.atan2(r[1, 0], r[0, 0])
        else:
            x = math.atan2(-r[1, 2], r[1, 1])
            y = math.atan2(-r[2, 0], sy)
            z = 0

        # Convert to degrees
        return np.degrees([x, y, z])

    def get_params(self):
        if self.cap is None or not self.cap.isOpened() or self.detector is None:
            return self.params
            
        ret, frame = self.cap.read()
        if not ret:
            return self.params
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        detection_result = self.detector.detect(mp_image)
        
        if detection_result.face_blendshapes:
            blendshapes = detection_result.face_blendshapes[0]
            scores = {s.category_name: s.score for s in blendshapes}
            
            # Mouth & Eyes
            self.params["mouthOpen"] = float(scores.get('jawOpen', 0.0))
            self.params["eyeBlinkL"] = float(1.0 - scores.get('eyeBlinkLeft', 0.0))
            self.params["eyeBlinkR"] = float(1.0 - scores.get('eyeBlinkRight', 0.0))
            
            eye_x_l = scores.get('eyeLookOutLeft', 0.0) - scores.get('eyeLookInLeft', 0.0)
            eye_x_r = scores.get('eyeLookInRight', 0.0) - scores.get('eyeLookOutRight', 0.0)
            self.params["eyeX"] = float(np.clip((eye_x_l + eye_x_r) * 1.5, -1, 1))
            
            eye_y = scores.get('eyeLookUpLeft', 0.0) - scores.get('eyeLookDownLeft', 0.0)
            self.params["eyeY"] = float(np.clip(eye_y * 2.0, -1, 1))

            # Head Rotation from Matrix
            if detection_result.facial_transformation_matrixes:
                matrix = detection_result.facial_transformation_matrixes[0]
                angles = self.get_euler_angles(matrix)
                
                # Live2D typical ranges: -30 to 30
                # angles[0] = Pitch (X), angles[1] = Yaw (Y), angles[2] = Roll (Z)
                # Map them carefully. MediaPipe axes might differ.
                self.params["headY"] = float(np.clip(angles[0], -30, 30))  # Pitch
                self.params["headX"] = float(np.clip(-angles[1], -30, 30)) # Yaw (inverted)
                self.params["headZ"] = float(np.clip(-angles[2], -30, 30)) # Roll (inverted)
            
        return self.params

    def release(self):
        if self.cap: self.cap.release()
        if self.detector: self.detector.close()

# --- Audio Tracking Class ---
class AudioTracker:
    def __init__(self):
        self.CHUNK = 1024
        self.p = pyaudio.PyAudio()
        try:
            self.stream = self.p.open(format=pyaudio.paInt16, channels=1, rate=44100, input=True, output=True, frames_per_buffer=self.CHUNK)
        except:
            self.stream = None
        self.volume = 0.0

    def get_volume(self):
        if not self.stream: return 0.0
        try:
            data = self.stream.read(self.CHUNK, exception_on_overflow=False)
            self.stream.write(data) 
            samples = np.frombuffer(data, dtype=np.int16)
            rms = np.sqrt(np.mean(samples.astype(float)**2))
            self.volume = float(np.clip(rms / 1200.0, 0, 1))
        except:
            self.volume = 0.0
        return self.volume

    def release(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()

def main():
    face = FaceTracker()
    audio = AudioTracker()
    
    html_file = os.path.abspath("index.html")
    window = webview.create_window('VTube Studio Python', url=html_file, width=400, height=600, transparent=True, on_top=True)

    running = True

    def update_loop():
        while running:
            try:
                p = face.get_params()
                vol = audio.get_volume()
                p["mouthOpen"] = max(p["mouthOpen"], vol)
                json_data = json.dumps(p)
                window.evaluate_js(f"if(window.updateFace) window.updateFace({json_data});")
            except Exception as e:
                print(e)
                break
            time.sleep(0.01)

    def start_app(win):
        threading.Thread(target=update_loop, daemon=True).start()

    try:
        # Debug mode disabled as requested
        webview.start(start_app, window, debug=False)
    finally:
        running = False
        face.release()
        audio.release()

if __name__ == '__main__':
    main()
