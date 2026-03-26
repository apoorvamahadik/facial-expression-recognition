import os
import numpy as np
import tensorflow as tf
from pathlib import Path


EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = len(EMOTIONS)
IMG_SIZE = 48


def load_from_directory(data_dir: str) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    data_path = Path(data_dir)

    for label_idx, emotion in enumerate(EMOTIONS):
        emotion_dir = data_path / emotion
        if not emotion_dir.exists():
            emotion_dir = data_path / emotion.capitalize()
        if not emotion_dir.exists():
            print(f"  Warning: folder not found for '{emotion}', skipping.")
            continue

        files = list(emotion_dir.glob("*.jpg")) + list(emotion_dir.glob("*.png"))
        print(f"  {emotion:<10} {len(files):>5} images")

        for fpath in files:
            img = tf.keras.utils.load_img(str(fpath), color_mode="grayscale", target_size=(IMG_SIZE, IMG_SIZE))
            arr = tf.keras.utils.img_to_array(img, dtype=np.uint8)
            X.append(arr)
            y.append(label_idx)

    return np.stack(X), np.array(y)


def build_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    augment: bool = False,
    shuffle: bool = True,
) -> tf.data.Dataset:
    X = X.astype(np.float32) / 255.0
    y_cat = tf.keras.utils.to_categorical(y, NUM_CLASSES).astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((X, y_cat))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), reshuffle_each_iteration=True)

    if augment:
        augmenter = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ])
        ds = ds.map(
            lambda x, y_: (augmenter(x, training=True), y_),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def preprocess_image(img_array: np.ndarray) -> np.ndarray:
    if img_array.ndim == 2:
        img_array = img_array[..., np.newaxis]
    img = tf.image.resize(img_array, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()[np.newaxis]