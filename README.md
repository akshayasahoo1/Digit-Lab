# Digit Lab: handwritten digit recognition with a CNN

Draw a digit (0-9) on a chalkboard canvas and a convolutional neural network reads it live.
You can also upload a photo, and a "How the model performs" tab shows accuracy, the learning curve and a confusion matrix.

## Run it
```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                                        # open http://127.0.0.1:5000
```
A trained model is already included (`model/digit_cnn_weights.npz`), so you can run the app straight away.

## Retrain / test
```bash
python train.py            # retrains, saves model + metrics (~3 min on CPU)
python -m tests.test_api   # end-to-end API test
```

## How it works
| Part | File | What it does |
|---|---|---|
| Data | `train.py` | scikit-learn digits (1,797 images, 8x8), 80/20 split + validation split, augmented 15x with rotation, zoom, shift, blur, contrast |
| Model | `train.py` | CNN: 4 x (Conv3x3 + BatchNorm + ReLU), 2 MaxPool, Dropout, Dense(128), Softmax(10) |
| Preprocessing | `preprocess.py` | crops the drawing, scales it to fit 8x8, centres it by centre of mass, normalises |
| Backend | `app.py` | Flask: `/api/predict`, `/api/metrics` |
| UI | `templates/index.html` | canvas drawing, live probabilities, upload with drag and drop, metrics dashboard, dark mode, mobile friendly |

## Results
Held-out test accuracy is about 99.4% (360 unseen images). See the Model tab for the confusion matrix.

## Tips and limits
- Draw large and centred, one digit at a time.
- The dataset is 8x8, so very unusual styles can be misread. The confidence bars show when the model is unsure.
- If you see a NumPy 2 / OpenCV warning, run `pip install -U opencv-python` (or `pip install "numpy<2"`). It is harmless.
- To use a different dataset (e.g. MNIST), replace the data loading in `train.py` and the input size in `preprocess.py`.
