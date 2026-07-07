import cv2
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("accident_mobilenet.keras")

IMG_SIZE = 224

def preprocess(frame):
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frame = frame / 255.0
    frame = np.expand_dims(frame, axis=0)
    return frame


VIDEO_PATH = "videos/test2.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)

accident_scores = []
frame_count = 0

FRAME_SKIP = 2   # Check more frames now

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    if frame_count % FRAME_SKIP != 0:
        continue

    img = preprocess(frame)

    pred = model.predict(img, verbose=0)[0][0]

    accident_scores.append(pred)

cap.release()


accident_scores = np.array(accident_scores)

total = len(accident_scores)

high = np.sum(accident_scores > 0.6)
medium = np.sum(accident_scores > 0.4)


print("Total Frames Checked:", total)
print("High Risk Frames (>0.6):", high)
print("Medium Risk Frames (>0.4):", medium)


# ================= DECISION =================

if high >= 2 or medium >= total * 0.25:
    print("🚨 ACCIDENT DETECTED")
else:
    print("✅ NO ACCIDENT")
