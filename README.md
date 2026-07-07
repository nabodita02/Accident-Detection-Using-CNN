# Accident Detection using MobileNetV2

## Overview
This project detects road accidents from video frames using a Convolutional Neural Network (CNN) based on MobileNetV2. The model is trained on a classified dataset of accident and non-accident images and predicts whether an accident has occurred in a video.

## Features
- Image preprocessing using OpenCV
- Transfer Learning with MobileNetV2
- Data augmentation for improved generalization
- Class imbalance handling using class weights
- Accident prediction on video frames

## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn

## Project Workflow
1. Preprocess accident and non-accident images.
2. Train a MobileNetV2-based CNN model.
3. Save the trained model.
4. Predict accidents from video frames.

## Dataset
The project uses a classified **Accident / Non-Accident** image dataset obtained from Kaggle. Images were preprocessed before training using grayscale conversion, Gaussian blur, CLAHE contrast enhancement, sharpening, and normalization.

## Project Structure

```
.
├── accident_mobilenet.keras/
├── preprocess_images.py
├── train_model.py
├── test_video.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train_model.py
```

Test on a video:

```bash
python test_video.py
```

## Future Improvements
- Real-time webcam accident detection
- Accident localization using object detection
- Performance optimization for real-time inference
