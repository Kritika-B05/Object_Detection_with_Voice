import torch
import cv2
import pyttsx3
import time
import numpy as np
import threading
import platform

# Initialize text-to-speech engine
try:
    engine = pyttsx3.init(driverName='sapi5' if platform.system() == 'Windows' else None)
    engine.setProperty('rate', 150)
except Exception as e:
    print("TTS engine error:", e)
    engine = None

# Threaded speech function
def speak(text):
    if engine:
        try:
            threading.Thread(target=lambda: [engine.say(text), engine.runAndWait()]).start()
        except Exception as e:
            print("TTS error:", e)

# Load YOLOv5 model
print("Loading YOLOv5 model...")
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
model.eval()

# Start video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

last_spoken = ""
last_time = time.time()

def draw_boxes(img, results):
    labels = results.xyxyn[0][:, -1].cpu().numpy()
    coords = results.xyxyn[0][:, :-1].cpu().numpy()
    confidences = results.xyxyn[0][:, 4].cpu().numpy()
    class_names = results.names

    h, w, _ = img.shape

    for label, coord, conf in zip(labels, coords, confidences):
        x1, y1, x2, y2 = int(coord[0]*w), int(coord[1]*h), int(coord[2]*w), int(coord[3]*h)
        class_name = class_names[int(label)]
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"{class_name} {conf:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1 - text_height - baseline), (x1 + text_width, y1), color, -1)
        cv2.putText(img, text, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    return img

print("Press 'q' or 'ESC' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame.")
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model(img)

    output_frame = draw_boxes(frame.copy(), results)
    cv2.imshow("YOLOv5 Detection", output_frame)

    current_time = time.time()
    labels = results.xyxyn[0][:, -1].cpu().numpy()
    class_names = results.names
    unique_labels = set([class_names[int(label)] for label in labels])
    names = ', '.join(unique_labels)

    if names and names != last_spoken and current_time - last_time > 3:
        print(f"Detected: {names}")
        speak(f"I see {names}")
        last_spoken = names
        last_time = current_time

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # ESC
        print("Exit key pressed.")
        break

cap.release()
cv2.destroyAllWindows()
