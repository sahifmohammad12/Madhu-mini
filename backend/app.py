
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from werkzeug.utils import secure_filename
import os
import numpy as np
import tensorflow as tf

# Load trained Alzheimer's classification models
MODEL_FOLDER = "models"

models = {
    "Custom CNN": tf.keras.models.load_model(
        os.path.join(MODEL_FOLDER, "custom_cnn.keras")
    ),
    "MobileNetV2": tf.keras.models.load_model(
        os.path.join(MODEL_FOLDER, "mobilenetv2.keras")
    ),
    "EfficientNetB0": tf.keras.models.load_model(
        os.path.join(MODEL_FOLDER, "efficientnetb0.keras")
    )
}

CLASS_NAMES = [
    "Non-Demented",
    "Very Mild Demented",
    "Mild Demented",
    "Moderate Demented"
]

def predict_mri(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    results = {}

    for model_name, model in models.items():
        predictions = model.predict(image_array, verbose=0)[0]
        predicted_index = int(np.argmax(predictions))

        results[model_name] = {
            "prediction": CLASS_NAMES[predicted_index],
            "scores": [
                round(float(score) * 100, 2)
                for score in predictions
            ]
        }

    return results

app = Flask(__name__)
CORS(app)

# Maximum upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Create upload folder
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Allowed image formats
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/")
def home():
    return jsonify({
        "message": "MindCare AI MRI Backend is running!"
    })


@app.route("/upload-mri", methods=["POST"])
def upload_mri():

    if "mri" not in request.files:
        return jsonify({"error": "No MRI image selected"}), 400

    file = request.files["mri"]

    if file.filename == "":
        return jsonify({"error": "Please select an image"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Only JPG and PNG are allowed"}), 400

    try:
        image = Image.open(file.stream)
        image.verify()

        file.stream.seek(0)
        image = Image.open(file.stream)

        filename = secure_filename(file.filename)

        save_path = os.path.join(UPLOAD_FOLDER, filename)
        image.save(save_path)
        predictions = predict_mri(save_path)

        return jsonify({
            "status": "success",
            "message": "MRI image uploaded successfully!",
            "filename": filename,
            "predictions": predictions,
            "disclaimer": "Research prototype only. This is not a medical diagnosis."
        })

    except Exception:
        return jsonify({
            "error": "Invalid or corrupted image"
        }), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
