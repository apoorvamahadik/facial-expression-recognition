import numpy as np
import tensorflow as tf
import cv2
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from data import EMOTIONS, preprocess_image


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]


class FERPredictor:
    def __init__(self, model_path: str):
        self.model = tf.keras.models.load_model(model_path)
        self._face_cascade = None

    @property
    def face_cascade(self):
        if self._face_cascade is None:
            xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._face_cascade = cv2.CascadeClassifier(xml)
        return self._face_cascade

    def predict_array(self, img_array: np.ndarray) -> Prediction:
        """Predict from a preprocessed (1, 48, 48, 1) float32 array."""
        probs = self.model.predict(img_array, verbose=0)[0]
        idx = int(np.argmax(probs))
        return Prediction(
            label=EMOTIONS[idx],
            confidence=float(probs[idx]),
            probabilities={e: float(p) for e, p in zip(EMOTIONS, probs)},
        )

    def predict_file(self, image_path: str) -> tuple[Prediction, Optional[np.ndarray]]:
        """
        Detect face in image, crop, and predict.
        Returns (prediction, cropped_face_uint8) or raises if no face found.
        """
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {image_path}")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        if len(faces) == 0:
            # Fall back to full image if no face detected
            face_gray = cv2.resize(gray, (48, 48))
        else:
            x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
            face_gray = cv2.resize(gray[y:y+h, x:x+w], (48, 48))

        face_arr = preprocess_image(face_gray)
        return self.predict_array(face_arr), face_gray


def predict_cli(model_path: str, image_path: str):
    predictor = FERPredictor(model_path)
    pred, _ = predictor.predict_file(image_path)
    print(f"\nPrediction : {pred.label} ({pred.confidence:.1%})")
    print("\nAll probabilities:")
    for emotion, prob in sorted(pred.probabilities.items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 30)
        print(f"  {emotion:<10} {bar:<30} {prob:.1%}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    predict_cli(args.model, args.image)
