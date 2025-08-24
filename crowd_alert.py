import cv2
from ultralytics import YOLO
import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime
import pygame
import tkinter as tk
from tkinter import messagebox

# === Firebase Initialization ===
cred = credentials.Certificate("firebase_key.json")  # Replace with your actual JSON key filename
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://crowdalertsystem-7fd2f-default-rtdb.firebaseio.com/'
})

# === Initialize Pygame Mixer for alert sound ===
pygame.mixer.init()
pygame.mixer.music.load("alert.mp3")  # Make sure this mp3 file is in the same folder

# === YOLOv8 Model Load ===
print("📦 Loading YOLOv8n model...")
model = YOLO("yolov8n.pt")
THRESHOLD = 6

# === Utility Functions ===
def send_alert_to_firebase(count):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ref = db.reference('alerts')
    ref.push({
        'timestamp': timestamp,
        'people_count': count
    })
    print("📤 Alert sent to Firebase")

def show_popup_alert(count):
    root = tk.Tk()
    root.withdraw()
    messagebox.showwarning("🚨 Crowd Alert!", f"{count} people detected!\nThreshold: {THRESHOLD}")
    root.destroy()

def play_alert_sound():
    pygame.mixer.music.play()

# === Live Webcam Detection ===
cap = cv2.VideoCapture(0)
print("🎥 Webcam started. Press 'Q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("❌ Could not access webcam.")
        break

    results = model.predict(frame, conf=0.25, classes=[0])  # Detect only 'person'
    boxes = results[0].boxes
    person_count = len(boxes) if boxes is not None else 0

    print(f"🧍 People Detected: {person_count}")

    if person_count > THRESHOLD:
        send_alert_to_firebase(person_count)
        play_alert_sound()
        show_popup_alert(person_count)

    # Display detection output
    annotated_frame = results[0].plot()
    cv2.imshow("Crowd Monitor - Live", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 Detection stopped by user.")
        break

cap.release()
cv2.destroyAllWindows()
