import tensorflow as tf

model_path = "model/asl_model.keras"
new_model_path = "model/new_asl_model.keras"

try:
    model = tf.keras.models.load_model(model_path)
    model.save(new_model_path, save_format="keras")
    print(f"✅ Model converted and saved as: {new_model_path}")
except Exception as e:
    print(f"❌ Error converting model: {e}")
