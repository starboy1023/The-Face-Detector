
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from PIL import Image
import os
import io
import base64

# Initialize Flask application
app = Flask(
    __name__,
    static_folder="static",
    static_url_path="/static"
)
# Maximum upload size: 4 MB
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

# Locate and load the trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "herbert_best.pt")

model = YOLO(MODEL_PATH)

# Allowed image formats
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Image detection endpoint
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "No image was uploaded."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Please select an image."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Only JPG, JPEG and PNG images are supported."
        }), 400

    try:
        # Read uploaded image directly into memory
        image = Image.open(file.stream).convert("RGB")

        # Run YOLO detection
        results = model.predict(
            source=image,
            conf=0.25,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        result = results[0]

        # Generate annotated image
        annotated_image = result.plot()
        output_image = Image.fromarray(annotated_image[:, :, ::-1])

        # Convert annotated image to Base64
        image_buffer = io.BytesIO()
        output_image.save(image_buffer, format="JPEG")

        image_base64 = base64.b64encode(
            image_buffer.getvalue()
        ).decode("utf-8")

        # Collect detection information
        detections = []

        for box in result.boxes:
            confidence = float(box.conf[0])

            detections.append({
                "class": "Herbert",
                "confidence": round(confidence * 100, 2)
            })

        return jsonify({
            "success": True,
            "detected": len(detections) > 0,
            "count": len(detections),
            "detections": detections,
            "image": f"data:image/jpeg;base64,{image_base64}"
        })

    except Exception:
        app.logger.exception("Image detection failed")
        return jsonify({
            "error": "Unable to process this image."
        }), 500


if __name__ == "__main__":
    app.run(debug=False)
