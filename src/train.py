"""Train the Fashion-MNIST CNN and save the best validation checkpoint."""
import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split

from src.models import build_cnn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("artifacts/fashion_mnist_cnn.keras"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    (x_all, y_all), _ = fashion_mnist.load_data()
    x_train, x_val, y_train, y_val = train_test_split(
        x_all, y_all, test_size=0.15, random_state=42, stratify=y_all
    )
    x_train = (x_train.astype("float32") / 255.0)[..., None]
    x_val = (x_val.astype("float32") / 255.0)[..., None]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = build_cnn()
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            ModelCheckpoint(args.output, monitor="val_loss", save_best_only=True),
        ],
    )
    print(f"Best checkpoint: {args.output}")


if __name__ == "__main__":
    main()
