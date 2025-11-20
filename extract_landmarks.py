import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

# Initialize Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

# Dataset Path
DATASET_PATH = "dataset"
CSV_FILE = "asl_landmarks.csv"

# Prepare CSV storage
landmark_list = []

# Loop through A-Z folders
for label in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(folder_path):
        continue

    print(f"Processing: {label}")

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        # Read image
        image = cv2.imread(img_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Detect hands
        result = hands.process(image_rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Extract 21 landmarks
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Append label (A-Z)
                landmarks.append(label)

                # Store the data
                landmark_list.append(landmarks)

# Convert to DataFrame & Save
columns = [f'X{i}' for i in range(1, 22)] + [f'Y{i}' for i in range(1, 22)] + [f'Z{i}' for i in range(1, 22)] + ['Label']
df = pd.DataFrame(landmark_list, columns=columns)
df.to_csv(CSV_FILE, index=False)

print(f"✅ Hand landmarks saved to {CSV_FILE}")
