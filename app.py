# =============================================================================
# Alzheimer's Detection — Flask Web Application
# Ensemble: MobileNetV2 + EfficientNetB0
# =============================================================================

import os
import uuid
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
MOBILENET_PATH    = "models/mobilenet_model.h5"
EFFICIENTNET_PATH = "models/efficientnet_model.h5"
IMAGE_SIZE        = (224, 224)
MOBILENET_WEIGHT    = 0.8  # Increased weight because of 90%+ accuracy
EFFICIENTNET_WEIGHT = 0.2  # Decreased weight to stop dragging down Normal predictions

# ── Load Models ───────────────────────────────────────────────────────────────
print("\n Loading models...")
mobilenet_model    = load_model(MOBILENET_PATH)
efficientnet_model = load_model(EFFICIENTNET_PATH)
print(" [OK] Both models loaded successfully!")

# ── Helper Functions ──────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_for_mobilenet(img_array):
    return img_array / 255.0

def preprocess_for_efficientnet(img_array):
    return efficientnet_preprocess(img_array.copy())

def predict_image(img_path):
    """
    Main prediction function — Smart routing ensemble.
    MobileNetV2 was trained on Kaggle MRI (bright augmented images).
    EfficientNetB0 was trained on OASIS MRI (darker clinical images).
    MobileNetV2 outputs ~0.000 for ALL OASIS-style images (domain mismatch).
    Strategy: if MobileNet score < 0.05, image is OASIS-style — rely on
    EfficientNetB0 alone with a calibrated threshold (0.12).
    """
    img       = image.load_img(img_path, target_size=IMAGE_SIZE, color_mode="rgb")
    img_array = image.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)

    mobilenet_input    = preprocess_for_mobilenet(img_batch.copy())
    efficientnet_input = preprocess_for_efficientnet(img_batch.copy())

    mobilenet_pred    = float(mobilenet_model.predict(mobilenet_input,       verbose=0)[0][0])
    efficientnet_pred = float(efficientnet_model.predict(efficientnet_input, verbose=0)[0][0])

    # Smart routing: detect OASIS-style images by MobileNet's near-zero output
    if mobilenet_pred < 0.05:
        # OASIS-style image: MobileNet is blind, use EfficientNet alone
        # EfficientNet Normal scores on OASIS range 0.07-0.45, so threshold = 0.12
        final_score = efficientnet_pred
        threshold   = 0.12
    else:
        # Kaggle MRI-style image: use weighted ensemble
        final_score = (MOBILENET_WEIGHT * mobilenet_pred +
                       EFFICIENTNET_WEIGHT * efficientnet_pred)
        threshold   = 0.45

    predicted_class = "Normal" if final_score >= threshold else "Alzheimer"
    confidence      = final_score if final_score >= threshold else 1 - final_score

    return {
        "predicted_class"       : predicted_class,
        "confidence_percent"    : round(confidence * 100, 1),
        "alzheimer_probability" : round((1 - final_score) * 100, 1),
        "normal_probability"    : round(final_score * 100, 1),
        "mobilenet_pred"        : round(mobilenet_pred * 100, 1),
        "efficientnet_pred"     : round(efficientnet_pred * 100, 1),
        "ensemble_score"        : round(final_score * 100, 1),
        "is_alzheimer"          : predicted_class == "Alzheimer",
    }

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Use JPG or PNG"}), 400

    # Save file with unique name
    ext      = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Predict
    result = predict_image(filepath)
    result["image_url"] = f"/static/uploads/{filename}"

    return jsonify(result)

@app.route("/about")
def about():
    return render_template("about.html")

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)