import os

# 1. Suppress TensorFlow Logs (MUST be at the very top)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
from PIL import Image
import gradio as gr

# 2. Load Model Globally (once at startup)
MODEL_PATH = "blood_cancer_model_best.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    # Important for debugging but keeps the startup clean
    model = None
    print(f"CRITICAL: Failed to load model: {e}")

def predict(img):
    """
    Inference function that returns plain text strings only.
    """
    # 3. Handle case where no image is uploaded
    if img is None:
        return "Please upload an image"

    if model is None:
        return "Error: Model not loaded. Please check model file path."

    try:
        # 4. Preprocessing Logic
        # Convert to RGB and resize to (224, 224)
        img = img.convert("RGB")
        img = img.resize((224, 224))
        
        # Normalize pixel values
        img_array = np.array(img) / 255.0
        
        # Expand dimensions correctly for batch processing (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)

        # 5. Run Model Prediction safely
        prediction = model.predict(img_array, verbose=0)
        prob = float(prediction[0][0])

        # 6. Correct Label Mapping and Return ONLY strings
        if prob > 0.5:
            return "No Cancer"
        else:
            return "Cancer Detected"

    except Exception as e:
        # 7. Return clean error message if something fails
        return f"Error during prediction: {str(e)}"

# 8. Gradio Interface (Production-ready)
# Using outputs="text" as requested to fix ValidationError
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Microscopy Slide Image"),
    outputs="text",
    title="Blood Cancer Detection",
    description="Detect signals of Leukemia from blood smear microscopy images. "
                "Upload a slide image to receive an instant classification.",
    allow_flagging="never"
)

# 9. Launch without examples to prevent crashes
if __name__ == "__main__":
    interface.launch(server_name="0.0.0.0")
