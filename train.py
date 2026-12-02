"""Train + evaluate the CNN. Run:  python train.py"""
import json, numpy as np, tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow import keras
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(7)
X, y = load_digits(return_X_y=True)
X = (X.reshape(-1, 8, 8, 1) / 16.0).astype("float32")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.15, stratify=ytr, random_state=7)

from model_def import build_model, save_weights
from scipy.ndimage import affine_transform, gaussian_filter
rng = np.random.default_rng(7)
def augment(imgs, labels, copies=14):
    """Random rotation, zoom and shift so the model copes with real handwriting."""
    out, lab = [imgs], [labels]
    for _ in range(copies):
        new = np.empty_like(imgs)
        for i, im in enumerate(imgs[:, :, :, 0]):
            a, z = rng.uniform(-.25, .25), rng.uniform(.85, 1.2)
            M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) / z
            off = np.array([3.5, 3.5]) - M @ np.array([3.5, 3.5]) + rng.uniform(-1, 1, 2)
            t = gaussian_filter(affine_transform(im, M, offset=off, order=1), rng.uniform(0, .7))
            new[i, :, :, 0] = np.clip(t / max(t.max(), 1e-6), 0, 1) ** rng.uniform(.7, 1.4)   # blur + contrast variety
        out.append(new); lab.append(labels)
    return np.concatenate(out), np.concatenate(lab)
Xtr, ytr = augment(Xtr, ytr)
model = build_model()
model.compile(keras.optimizers.Adam(2e-3), "sparse_categorical_crossentropy")

class Acc(keras.callbacks.Callback):
    """Adds accuracy / val_accuracy to the logs (built-in metric is broken on some TF builds)."""
    def on_epoch_end(self, epoch, logs=None):
        sub = np.random.default_rng(epoch).choice(len(Xtr), 3000, replace=False)
        logs["accuracy"] = float((self.model.predict(Xtr[sub], verbose=0).argmax(1) == ytr[sub]).mean())
        logs["val_accuracy"] = float((self.model.predict(Xva, verbose=0).argmax(1) == yva).mean())
        print(f"  acc={logs['accuracy']:.4f} val_acc={logs['val_accuracy']:.4f}")
hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=64, verbose=2,
                 callbacks=[Acc(), keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=3, factor=.5, verbose=1),
                            keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)])

pred = model.predict(Xte, verbose=0).argmax(1)
rep = classification_report(yte, pred, output_dict=True)
print(classification_report(yte, pred))
save_weights(model)
json.dump({"test_accuracy": float((pred == yte).mean()), "test_samples": int(len(yte)),
           "train_samples": int(len(ytr)), "params": int(model.count_params()),
           "confusion": confusion_matrix(yte, pred).tolist(),
           "per_class": {str(d): {"precision": rep[str(d)]["precision"], "recall": rep[str(d)]["recall"]} for d in range(10)},
           "history": {k: [float(v) for v in hist.history[k]] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}},
          open("model/metrics.json", "w"))
print("Saved. Test accuracy:", (pred == yte).mean())
