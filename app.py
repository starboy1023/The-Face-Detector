
from flask import Flask, render_template, request, jsonify
from PIL import Image, UnidentifiedImageError
import os
import io
import base64

# Flask application
app = Flask(
    __name__,
    static_folder="static",
    static_url_path="/static"
)

app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "herbert_best.pt")

# Model is loaded only when a detection is requested
model = None

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def get_model():
    global model

    if model is None:
        from ultralytics import YOLO
        model = YOLO(MODEL_PATH)

    return model


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "model_file_exists": os.path.isfile(MODEL_PATH),
        "model_loaded": model is not None
    })


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "No image was uploaded."}), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({"error": "Please select an image."}), 400

    extension = file.filename.rsplit(".", 1)[-1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({
            "error": "Only JPG, JPEG and PNG images are supported."
        }), 400

    try:
        image_data = file.read()

        if not image_data:
            return jsonify({"error": "The uploaded image is empty."}), 400

        image = Image.open(io.BytesIO(image_data))
        image.verify()

        image = Image.open(io.BytesIO(image_data)).convert("RGB")

        detector = get_model()

        results = detector.predict(
            source=image,
            conf=0.25,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        result = results[0]

        annotated = result.plot()

        output_image = Image.fromarray(annotated[:, :, ::-1])

        buffer = io.BytesIO()
        output_image.save(buffer, format="JPEG", quality=85)

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        detections = [
            {
                "class": "Herbert",
                "confidence": round(
                    float(box.conf[0]) * 100, 2
                )
            }
            for box in result.boxes
        ]

        return jsonify({
            "success": True,
            "detected": bool(detections),
            "count": len(detections),
            "detections": detections,
            "image": f"data:image/jpeg;base64,{encoded}"
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "The uploaded file is not a valid image."
        }), 400

    except Exception as error:
        app.logger.exception("Detection failed")

        return jsonify({
            "error": str(error),
            "error_type": type(error).__name__
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image must not exceed 4 MB."
    }), 413


if __name__ == "__main__":
    app.run(debug=False)
