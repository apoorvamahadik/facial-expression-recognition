import os
import uuid
import base64
from pathlib import Path
from io import BytesIO

import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template, abort
from werkzeug.utils import secure_filename

from predict import FERPredictor

MODEL_PATH  = os.getenv("MODEL_PATH", "models/best_model.keras")
UPLOAD_DIR  = Path("static/uploads")
MAX_BYTES   = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
predictor = FERPredictor(MODEL_PATH)


def allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def face_annotated_b64(image_path: str, label: str, confidence: float) -> str:
    """Draw bounding box + label on detected face; return base64 PNG."""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = predictor.face_cascade
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

    color = (126, 232, 194)
    if len(faces):
        x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label_text = f"{label} {confidence:.0%}"
        cv2.putText(img, label_text, (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    _, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        abort(400, "No file part")

    file = request.files["file"]
    if file.filename == "":
        abort(400, "No file selected")
    if not allowed(file.filename):
        abort(400, "Unsupported file type")

    filename  = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    save_path = str(UPLOAD_DIR / filename)
    file.save(save_path)

    try:
        pred, _ = predictor.predict_file(save_path)
    except Exception as e:
        os.remove(save_path)
        abort(500, str(e))

    annotated = face_annotated_b64(save_path, pred.label, pred.confidence)
    os.remove(save_path)  # don't persist uploads

    return jsonify({
        "label":         pred.label,
        "confidence":    round(pred.confidence, 4),
        "probabilities": {k: round(v, 4) for k, v in pred.probabilities.items()},
        "annotated_img": annotated,
    })


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
