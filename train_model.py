import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the dataset
df = pd.read_csv("asl_landmarks.csv")

# Separate features and labels
X = df.iloc[:, :-1].values  # All columns except the last one (landmarks)
y = df.iloc[:, -1].values   # Last column (Labels)

# Split into Training & Testing (80-20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Model
print("🔄 Training Model...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Test Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

# Save Model
joblib.dump(model, "asl_model.pkl")
print("✅ Model saved as asl_model.pkl")
