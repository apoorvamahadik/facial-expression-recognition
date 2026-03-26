import argparse
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from model import build_fer_model
from data import load_from_directory, build_dataset, EMOTIONS, NUM_CLASSES


def cosine_decay_with_warmup(epoch, lr, warmup_epochs=5, total_epochs=100, base_lr=1e-3, min_lr=1e-5):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


def plot_history(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set(title="Loss", xlabel="Epoch"); axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set(title="Accuracy", xlabel="Epoch"); axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def train(args):
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading dataset...")
    print("Train:")
    X_train, y_train = load_from_directory(args.train_dir)
    print("Val:")
    X_val, y_val     = load_from_directory(args.val_dir)
    print(f"  Train: {len(X_train)} | Val: {len(X_val)}")

    train_ds = build_dataset(X_train, y_train, args.batch_size, augment=True, shuffle=True)
    val_ds   = build_dataset(X_val,   y_val,   args.batch_size, augment=False, shuffle=False)

    model = build_fer_model(NUM_CLASSES)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(args.output_dir, "best_model.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.LearningRateScheduler(
            lambda epoch, lr: cosine_decay_with_warmup(
                epoch, lr, total_epochs=args.epochs, base_lr=args.lr
            )
        ),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(args.output_dir, "logs")),
        tf.keras.callbacks.CSVLogger(os.path.join(args.output_dir, "training_log.csv")),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs, callbacks=callbacks,
    )

    plot_history(history, args.output_dir)

    print("\nEvaluating on validation set...")
    y_pred = np.argmax(model.predict(val_ds), axis=1)
    print(classification_report(y_val, y_pred, target_names=EMOTIONS))
    plot_confusion_matrix(y_val, y_pred, args.output_dir)

    model.save(os.path.join(args.output_dir, "final_model.keras"))
    print(f"\nModel saved to {args.output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir",  required=True, help="Path to train/ folder")
    parser.add_argument("--val_dir",    required=True, help="Path to test/ folder")
    parser.add_argument("--output_dir", default="models", help="Where to save checkpoints")
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-3)
    train(parser.parse_args())