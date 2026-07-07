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
