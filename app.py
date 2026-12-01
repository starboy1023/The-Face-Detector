
from flask import Flask, render_template, request, jsonify
from PIL import Image, UnidentifiedImageError
import os
import io
import base64
import logging

# --------------------------------------------------
# Flask configuration
# --------------------------------------------------

app = Flask(
    __name__,
    static_folder="static",
    static_url_path="/static"
)

app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

logging.basicConfig(level=logging.INFO)

# --------------------------------------------------
# Project configuration
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "herbert_best.pt")

model = None

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


# --------------------------------------------------
# Load YOLO only when detection is requested
# --------------------------------------------------

def get_model():
    global model

    if model is None:
        from ultralytics import YOLO

        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        model = YOLO(MODEL_PATH)

    return model


# --------------------------------------------------
# Home page
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "model_file_exists": os.path.isfile(MODEL_PATH),
        "model_loaded": model is not None
    })


# --------------------------------------------------
# Image detection
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    image_data = b""
    file = None

    try:
        # Check uploaded file
        if "image" not in request.files:
            return jsonify({
                "error": "No image was received.",
                "received_fields": list(request.files.keys())
            }), 400

        file = request.files["image"]

        if not file.filename:
            return jsonify({
                "error": "Please select an image."
            }), 400

        extension = file.filename.rsplit(".", 1)[-1].lower()

        if extension not in ALLOWED_EXTENSIONS:
            return jsonify({
                "error": "Unsupported file extension.",
                "filename": file.filename,
                "extension": extension
            }), 400

        # Read uploaded image
        image_data = file.read()

        if not image_data:
            return jsonify({
                "error": "The uploaded file is empty.",
                "filename": file.filename,
                "file_size": 0
            }), 400

        # Open and validate image
        try:
            image = Image.open(io.BytesIO(image_data))
            image_format = image.format
            image.verify()

            image = Image.open(
                io.BytesIO(image_data)
            ).convert("RGB")

        except (UnidentifiedImageError, OSError) as error:
            app.logger.exception("Image validation failed")

            return jsonify({
                "error": "Pillow could not read the uploaded image.",
                "details": str(error),
                "filename": file.filename,
                "content_type": file.content_type,
                "file_size": len(image_data),
                "file_signature": image_data[:16].hex()
            }), 400

        # Load model and run detection
        detector = get_model()

        results = detector.predict(
            source=image,
            conf=0.25,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes
        annotated = result.plot()

        output_image = Image.fromarray(
            annotated[:, :, ::-1]
        )

        # Compress result image
        buffer = io.BytesIO()

        output_image.save(
            buffer,
            format="JPEG",
            quality=85,
            optimize=True
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        # Collect detections
        detections = []

        for box in result.boxes:
            detections.append({
                "class": "Herbert",
                "confidence": round(
                    float(box.conf[0]) * 100, 2
                )
            })

        return jsonify({
            "success": True,
            "detected": bool(detections),
            "count": len(detections),
            "detections": detections,
            "image": f"data:image/jpeg;base64,{encoded}"
        })

    except Exception as error:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed.",
            "details": str(error),
            "error_type": type(error).__name__
        }), 500


# --------------------------------------------------
# File size error
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image must not exceed 4 MB."
    }), 413


# --------------------------------------------------
# Run locally
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False)
