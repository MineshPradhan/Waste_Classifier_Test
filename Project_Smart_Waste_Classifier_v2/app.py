"""
app.py
------
Flask backend for the AI-Based Smart Waste Classification and Management System.

Key design points:
  - The Keras model is loaded ONCE at startup (utils.prediction.load_model_once),
    never per-request.
  - Prediction history is persisted to a small JSON file (history/history.json)
    — no personal information is stored, only image filename, prediction,
    confidence, and timestamp.
  - Handles both file-upload and webcam-captured (base64 dataURL) images
    through the same underlying prediction pipeline.
  - Validates file type/size, uses secure filenames, and returns friendly
    JSON error messages instead of raw stack traces.
"""

import os
import io
import json
import base64
import uuid
import datetime

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

from utils.prediction import (
    predict_image,
    generate_gradcam,
    load_model_once,
    get_class_names,
)
from utils.waste_info import WASTE_INFO, CLASS_NAMES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
HISTORY_FILE = os.path.join(BASE_DIR, "history", "history.json")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB upload limit
MAX_UPLOADS_KEPT = 200                # matches the history cap; see prune_uploads()

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------------------------------------------------------------------
# Load the model once at process startup (not per-request)
# ---------------------------------------------------------------------------
try:
    load_model_once()
    MODEL_READY = True
except Exception as e:
    print(f"[WARNING] Model not loaded at startup: {e}")
    MODEL_READY = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_history() -> list:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []


def save_history_entry(entry: dict) -> None:
    history = load_history()
    history.insert(0, entry)      # most recent first
    history = history[:200]       # cap history size
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def prune_uploads(keep: int = MAX_UPLOADS_KEPT) -> None:
    """
    Keep only the newest `keep` uploaded images.

    History is capped at 200 entries but the original code never deleted the
    image files, so uploads/ grew forever — on a free hosting tier that
    eventually fills the disk and takes the app down.
    """
    try:
        files = [
            os.path.join(UPLOAD_FOLDER, f)
            for f in os.listdir(UPLOAD_FOLDER)
            if not f.startswith(".")
        ]
        files = [f for f in files if os.path.isfile(f)]
        if len(files) <= keep:
            return
        files.sort(key=os.path.getmtime, reverse=True)
        for stale in files[keep:]:
            try:
                os.remove(stale)
            except OSError:
                pass
    except OSError:
        pass


def decode_base64_image(data_url: str) -> bytes:
    """Decode a webcam-captured base64 dataURL (e.g. 'data:image/png;base64,...') into raw bytes."""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return base64.b64decode(data_url)


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classifier")
def classifier():
    return render_template("classifier.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/guide")
def guide():
    return render_template("guide.html", waste_info=WASTE_INFO)


@app.route("/history")
def history_page():
    return render_template("history.html")


@app.route("/about")
def about():
    return render_template("about.html")


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Accepts either:
      - multipart/form-data with a file field named "image" (drag-drop / browse), OR
      - JSON body {"image_data": "data:image/png;base64,..."} (webcam capture)
    """
    if not MODEL_READY:
        return jsonify({
            "error": "model_unavailable",
            "message": "The AI model is currently unavailable. Please try again shortly."
        }), 503

    try:
        image_bytes = None
        source_name = None
        explain = request.args.get("explain", "false").lower() == "true"

        if "image" in request.files:
            file = request.files["image"]
            if file.filename == "":
                return jsonify({"error": "no_image", "message": "No image was uploaded."}), 400
            if not allowed_file(file.filename):
                return jsonify({
                    "error": "unsupported_format",
                    "message": "Unsupported image format. Please upload a JPG, PNG, or WEBP image."
                }), 400
            filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
            image_bytes = file.read()
            source_name = filename

        elif request.is_json:
            # NOTE: the original condition was
            #   `request.is_json and "image_data" in request.get_json(silent=True) or {}`
            # `and` binds tighter than `or`, so this parsed as
            #   `(is_json and "image_data" in payload) or {}`
            # which evaluates to a falsy {} whenever the key is missing, and
            # raises TypeError ("in None") on malformed JSON. Split out properly.
            payload = request.get_json(silent=True) or {}
            data_url = payload.get("image_data")
            if not data_url:
                return jsonify({"error": "no_image", "message": "No image data received."}), 400
            try:
                image_bytes = decode_base64_image(data_url)
            except Exception:
                return jsonify({
                    "error": "corrupted_image",
                    "message": "The captured image could not be decoded. Please try again."
                }), 400
            source_name = f"webcam_{uuid.uuid4().hex}.png"

        else:
            return jsonify({"error": "no_image", "message": "No image was provided."}), 400

        if not image_bytes or len(image_bytes) == 0:
            return jsonify({"error": "no_image", "message": "The uploaded image was empty."}), 400

        # Predict FIRST, then persist. The original saved every uploaded byte
        # stream to disk before validating it, so corrupt/hostile files were
        # stored anyway and the folder grew without limit.
        try:
            result = predict_image(image_bytes)
        except Exception:
            return jsonify({
                "error": "corrupted_image",
                "message": "This image could not be processed. Please upload a clear, valid image file."
            }), 400

        save_path = os.path.join(UPLOAD_FOLDER, source_name)
        with open(save_path, "wb") as f:
            f.write(image_bytes)
        prune_uploads()

        # Optional Grad-CAM explanation
        if explain:
            try:
                # Index against the MODEL's class order (class_indices.json),
                # not the hardcoded CLASS_NAMES list in waste_info.py. They
                # happen to match today, but if the dataset folders ever change
                # the old code would have highlighted the wrong class silently.
                class_idx = get_class_names().index(result["predicted_class"])
                result["gradcam"] = generate_gradcam(image_bytes, class_idx)
            except Exception as e:
                print("Grad-CAM generation failed:", e)
                result["gradcam"] = None

        # Persist to history (no personal information stored)
        entry = {
            "id": uuid.uuid4().hex,
            "image_filename": source_name,
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "biodegradable": result["waste_info"]["biodegradable"],
            "recyclable": result["waste_info"]["recyclable"],
            "timestamp": datetime.datetime.now().isoformat(),
        }
        save_history_entry(entry)

        result["history_id"] = entry["id"]
        result["image_url"] = f"/uploads/{source_name}"
        return jsonify(result), 200

    except RequestEntityTooLarge:
        return jsonify({
            "error": "file_too_large",
            "message": "The image is too large. Please upload a file under 8 MB."
        }), 413
    except Exception as e:
        print("Unexpected server error:", e)
        return jsonify({
            "error": "server_error",
            "message": "Something went wrong while analyzing your image. Please try again."
        }), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify(load_history())


@app.route("/api/history/clear", methods=["POST"])
def api_history_clear():
    with open(HISTORY_FILE, "w") as f:
        json.dump([], f)
    return jsonify({"status": "cleared"})


@app.route("/api/dashboard-stats", methods=["GET"])
def api_dashboard_stats():
    history = load_history()
    total = len(history)

    class_counts = {c: 0 for c in CLASS_NAMES}
    biodeg_count = 0
    non_biodeg_count = 0
    recyclable_count = 0
    non_recyclable_count = 0
    confidences = []

    for entry in history:
        cls = entry.get("predicted_class")
        if cls in class_counts:
            class_counts[cls] += 1
        if entry.get("biodegradable") is True:
            biodeg_count += 1
        elif entry.get("biodegradable") is False:
            non_biodeg_count += 1
        recyclable_str = str(entry.get("recyclable", "")).lower()
        if recyclable_str.startswith("yes"):
            recyclable_count += 1
        elif recyclable_str.startswith("no"):
            non_recyclable_count += 1
        confidences.append(entry.get("confidence", 0))

    most_frequent = max(class_counts, key=class_counts.get) if total > 0 else None
    avg_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0

    return jsonify({
        "total_classifications": total,
        "class_counts": class_counts,
        "most_frequent_class": most_frequent,
        "biodegradable_vs_non": {"biodegradable": biodeg_count, "non_biodegradable": non_biodeg_count},
        "recyclable_vs_non": {"recyclable": recyclable_count, "non_recyclable": non_recyclable_count},
        "average_confidence": avg_confidence,
        "recent": history[:10],
    })


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/api/health")
def health():
    """Health probe. Useful for uptime monitors and for debugging deploys."""
    info = {"status": "ok" if MODEL_READY else "degraded", "model_ready": MODEL_READY}
    if MODEL_READY:
        try:
            info["classes"] = get_class_names()
        except Exception:
            pass
    return jsonify(info), (200 if MODEL_READY else 503)


# ---------------------------------------------------------------------------
# Error handlers -> friendly JSON/HTML instead of raw tracebacks
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def handle_413(e):
    return jsonify({"error": "file_too_large", "message": "The uploaded file is too large (max 8 MB)."}), 413


@app.errorhandler(404)
def handle_404(e):
    return render_template("error.html", code=404, message="Page not found."), 404


@app.errorhandler(500)
def handle_500(e):
    return render_template("error.html", code=500, message="Something went wrong on our end."), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)