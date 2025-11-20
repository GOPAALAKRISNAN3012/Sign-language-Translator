# import os
# import cv2
# import numpy as np
# import mediapipe as mp
# import tensorflow as tf
# from collections import deque

# class ASLTranslator:
#     def __init__(self):
#         self.cap = cv2.VideoCapture(0)
        
#         # Define absolute model path
#         self.model_path = os.path.join("model", "asl_model.keras")

#         # Check if model file exists
#         if not os.path.exists(self.model_path):
#             raise FileNotFoundError(f"🚨 Model file not found: {self.model_path}")
        
#         # Load model
#         self.model = tf.keras.models.load_model(self.model_path)

#         # Labels (A-Z)
#         self.labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
#         self.letter_buffer = deque(maxlen=5)  # Shorter buffer for real-time prediction

#         # Initialize Mediapipe Hands
#         self.mp_hands = mp.solutions.hands
#         self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=1)

#     def extract_landmarks(self, frame):
#         """Extracts 21 hand landmarks (x, y, z) from a frame."""
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = self.hands.process(rgb)

#         if results.multi_hand_landmarks:
#             for hand_landmarks in results.multi_hand_landmarks:
#                 landmarks = []
#                 for lm in hand_landmarks.landmark:
#                     landmarks.extend([lm.x, lm.y, lm.z])  # Collect x, y, z coords
#                 return np.array(landmarks).reshape(1, -1)  # Shape (1, 63)
#         return None  # No hand detected

#     def get_processed_frame(self):
#         """Processes frame & predicts the sign language letter."""
#         ret, frame = self.cap.read()
#         if not ret:
#             return np.zeros((480, 640, 3), dtype=np.uint8)

#         hand_features = self.extract_landmarks(frame)

#         if hand_features is not None:
#             # Ensure input shape matches model expectations
#             prediction = self.model.predict(hand_features, verbose=0)
#             char = self.labels[np.argmax(prediction)]
#             self.letter_buffer.append(char)  # Store the predicted character

#             # Display prediction on frame
#             cv2.putText(frame, f"Prediction: {char}", (50, 50),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

#         return frame

#     def get_predicted_letter(self):
#         """Returns the most frequent predicted letter from buffer."""
#         if self.letter_buffer:
#             return max(set(self.letter_buffer), key=self.letter_buffer.count)
#         return ''

# import mediapipe as mp
# import cv2
# import numpy as np
# import joblib

# class ASLTranslator:
#     def __init__(self):
#         self.cap = cv2.VideoCapture(0)
        
#         # Initialize Mediapipe Hands
#         self.mp_hands = mp.solutions.hands
#         self.hands = self.mp_hands.Hands(max_num_hands=1)
#         self.mp_drawing = mp.solutions.drawing_utils  # To draw landmarks
#         self.model = joblib.load("asl_model.pkl")  # Load trained model
#         self.labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
#         self.letter_buffer = []

#     def get_processed_frame(self):
#         ret, frame = self.cap.read()
#         if not ret:
#             return np.zeros((480, 640, 3), dtype=np.uint8)

#         # Convert frame to RGB
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         result = self.hands.process(rgb)

#         if result.multi_hand_landmarks:
#             for hand_landmarks in result.multi_hand_landmarks:
#                 # Draw landmarks on the frame
#                 self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

#                 # Extract and normalize landmarks (x, y, z)
#                 landmarks = []
#                 for lm in hand_landmarks.landmark:
#                     landmarks.extend([lm.x, lm.y, lm.z])

#                 # Reshape to match model input shape and normalize (if required by model)
#                 landmarks = np.array(landmarks).reshape(1, -1)  # Flatten to a 1D array

#                 # Predict the letter
#                 predicted_letter = self.predict_letter(landmarks)

#                 # Display the predicted letter
#                 cv2.putText(frame, f"Prediction: {predicted_letter}", (50, 50),
#                             cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
#         return frame

#     def predict_letter(self, landmarks):
#         # Predict letter using the model
#         prediction = self.model.predict(landmarks)[0]
#         predicted_letter = self.labels[prediction]  # Map prediction to corresponding letter
#         return predicted_letter


#===============================================
import mediapipe as mp
import cv2
import numpy as np
import joblib

class ASLTranslator:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        
        # Initialize Mediapipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1)
        self.mp_drawing = mp.solutions.drawing_utils  # To draw landmarks
        self.model = joblib.load("asl_model.pkl")  # Load trained model
        self.labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.letter_buffer = []  # Stores the last few predicted letters

    def get_processed_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return np.zeros((480, 640, 3), dtype=np.uint8)

        # Convert frame to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Draw landmarks on the frame
                self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                # Extract and normalize landmarks (x, y, z)
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Reshape to match model input shape and normalize (if required by model)
                landmarks = np.array(landmarks).reshape(1, -1)  # Flatten to a 1D array

                # Predict the letter
                predicted_letter = self.predict_letter(landmarks)

                # Add letter to buffer
                if predicted_letter:
                    self.letter_buffer.append(predicted_letter)

                # Display the predicted letter
                cv2.putText(frame, f"Prediction: {predicted_letter}", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return frame

    def predict_letter(self, landmarks):
        """Predicts the letter using the trained model."""
        prediction = self.model.predict(landmarks)[0]
        return self.labels[prediction]  # Convert numeric output to a letter

    def get_predicted_letter(self):
        """Returns the most frequent predicted letter from buffer."""
        if self.letter_buffer:
            return self.letter_buffer[-1]  # Return the last predicted letter
        return ''
