import os
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path


EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
IMG_SIZE = 48
NUM_CLASSES = 7


def load_fer2013(csv_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse FER-2013 CSV (from Kaggle) into train/val arrays.
    CSV columns: emotion, pixels, Usage
    """
    df = pd.read_csv(csv_path)

    def parse_pixels(pixel_str):
        return np.array(pixel_str.split(), dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE, 1)

    train_df = df[df["Usage"] == "Training"]
    val_df   = df[df["Usage"].isin(["PublicTest", "PrivateTest"])]

    X_train = np.stack(train_df["pixels"].apply(parse_pixels).values)
    y_train = train_df["emotion"].values

    X_val   = np.stack(val_df["pixels"].apply(parse_pixels).values)
    y_val   = val_df["emotion"].values

    return X_train, y_train, X_val, y_val


def build_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    augment: bool = False,
    shuffle: bool = True,
) -> tf.data.Dataset:
    X = X.astype(np.float32) / 255.0
    y = tf.keras.utils.to_categorical(y, NUM_CLASSES).astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((X, y))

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
    """Preprocess a single HxW or HxWx1 uint8 image for inference."""
    if img_array.ndim == 2:
        img_array = img_array[..., np.newaxis]
    img = tf.image.resize(img_array, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()[np.newaxis]  # (1, 48, 48, 1)
