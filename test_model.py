import tensorflow as tf

model_path = "model/asl_model.keras"

try:
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully!")
except Exception as e:
    print("❌ Error loading model:", e)
