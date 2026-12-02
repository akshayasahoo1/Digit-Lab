"""Model architecture + version-proof weight loading (weights live in a plain .npz file)."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

def _block(f):
    return [layers.Conv2D(f, 3, padding="same", use_bias=False), layers.BatchNormalization(), layers.ReLU()]

def build_model():
    return keras.Sequential([
        keras.Input((8, 8, 1)),
        *_block(32), *_block(32), layers.MaxPool2D(), layers.Dropout(0.2),
        *_block(64), *_block(64), layers.MaxPool2D(), layers.Dropout(0.25),
        layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dropout(0.4),
        layers.Dense(10, activation="softmax")], name="digit_cnn")

def save_weights(model, path="model/digit_cnn_weights.npz"):
    np.savez(path, *model.get_weights())

def load_model(path="model/digit_cnn_weights.npz"):
    model = build_model()
    data = np.load(path)
    model.set_weights([data[f"arr_{i}"] for i in range(len(data.files))])
    return model
