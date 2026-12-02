"""End-to-end check: render digits like a user would draw them and call the real API.  Run: python -m tests.test_api"""
import base64, glob, io, random
from PIL import Image, ImageDraw, ImageFont
from app import app

fonts = [f for f in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True) if "Bold" not in f and "Mono" not in f][:6] or [None]
random.seed(1); c = app.test_client(); ok = n = 0
for d in range(10):
    for fp in fonts:
        im = Image.new("RGBA", (560, 560), (31, 58, 51, 255)); dr = ImageDraw.Draw(im)
        f = ImageFont.truetype(fp, random.randint(260, 420)) if fp else ImageFont.load_default(300)
        dr.text((random.randint(60, 160), random.randint(0, 80)), str(d), font=f, fill=(244, 247, 243, 255), stroke_width=14, stroke_fill=(244, 247, 243, 255))
        buf = io.BytesIO(); im.save(buf, "PNG")
        r = c.post("/api/predict", json={"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}).get_json()
        n += 1; ok += r.get("digit") == d
print(f"canvas pipeline: {ok}/{n} correct with {len(fonts)} fonts")
assert c.get("/").status_code == 200 and c.get("/api/metrics").get_json()["test_accuracy"] > .95
blank = Image.new("RGBA", (560, 560), (31, 58, 51, 255)); b = io.BytesIO(); blank.save(b, "PNG")
assert "error" in c.post("/api/predict", json={"image": base64.b64encode(b.getvalue()).decode()}).get_json()
assert c.post("/api/predict", json={"image": "garbage"}).status_code == 400
print("API checks passed")
