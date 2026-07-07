
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils import class_weight

# SETTINGS
DATA_PATH = "frames/processed"
IMG_SIZE = (224, 224)      # MobileNet needs 224
BATCH_SIZE = 32
EPOCHS = 20

# DATA 
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_data = datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# CLASS WEIGHTS
labels = train_data.classes

weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)

class_weights = dict(enumerate(weights))

print("Class Weights:", class_weights)

# MOBILE NET BASE
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False   # Freeze base model

#  CUSTOM HEAD 
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# COMPILE 
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(),
        tf.keras.metrics.Recall()
    ]
)

model.summary()

#  EARLY STOP 
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# TRAIN 
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[early_stop],
    class_weight=class_weights
)

# SAVE 
model.save("accident_mobilenet.keras")

print("Training Completed Successfully!")

# Final Training and Validation Accuracy

final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

print("\nFinal Training Accuracy:", round(final_train_acc * 100, 2), "%")
print("Final Validation Accuracy:", round(final_val_acc * 100, 2), "%")

Second Training File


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


VIDEO_PATH = "videos/test1.mp4"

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

Video testing file . 

and the dataset i took it from kaggle . it is a classified dataset - accident and non accident . i just preprocessed them

import cv2
import os
import numpy as np


# Function to enhance image
def enhance_image(img):

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Remove noise
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # Improve contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    contrast = clahe.apply(blur)

    # Sharpen
    kernel = np.array([[0,-1,0],
                       [-1,5,-1],
                       [0,-1,0]])
    sharp = cv2.filter2D(contrast, -1, kernel)

    # Normalize
    final = sharp / 255.0

    return final


# Process both classes
classes = ["accident", "no_accident"]

for cls in classes:

    input_folder = f"frames/{cls}"
    output_folder = f"frames/processed/{cls}"

    os.makedirs(output_folder, exist_ok=True)

    print(f"Processing {cls} images...")

    for file in os.listdir(input_folder):

        img_path = os.path.join(input_folder, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        enhanced = enhance_image(img)

        save_path = os.path.join(output_folder, file)

        cv2.imwrite(save_path, enhanced * 255)

    print(f"{cls} completed!")


print("All preprocessing done successfully!")
