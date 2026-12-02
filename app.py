"""Digit Lab web app. Run:  python app.py  then open http://127.0.0.1:5000"""
import base64, io, json, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from model_def import load_model
from preprocess import to_8x8

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
model = load_model()
metrics = json.load(open("model/metrics.json"))

def classify(img, invert=False):
    x = to_8x8(img, invert)
    if x is None:
        return {"error": "Nothing to read yet. Draw a digit or upload a clearer image."}
    probs = model.predict((x / 16.0)[None, :, :, None].astype("float32"), verbose=0)[0]
    return {"digit": int(probs.argmax()), "probs": [round(float(p), 4) for p in probs],
            "input": [[round(float(v), 2) for v in r] for r in x]}

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/api/metrics")
def get_metrics():
    return jsonify(metrics)

@app.post("/api/predict")
def predict():
    """Accepts JSON {image: dataURL} from the canvas, or a multipart 'file' upload."""
    try:
        if "file" in request.files:
            return jsonify(classify(Image.open(request.files["file"].stream), invert=request.form.get("invert") == "1"))
        data = (request.get_json(silent=True) or {}).get("image", "")
        img = Image.open(io.BytesIO(base64.b64decode(data.split(",")[-1])))
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255)); bg.alpha_composite(img.convert("RGBA"))
        return jsonify(classify(bg))
    except Exception:
        return jsonify({"error": "That image couldn't be read. Try a PNG or JPG."}), 400

if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 5000)))
