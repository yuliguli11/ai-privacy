import os
import uuid
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import io

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}
MAX_CONTENT_LENGTH = 20 * 1024 * 1024  # 20 MB

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

STRENGTH_PRESETS = {
    "subtle":   {"epsilon": 0.03, "steps": 30, "alpha": 0.003},
    "balanced": {"epsilon": 0.06, "steps": 40, "alpha": 0.004},
    "strong":   {"epsilon": 0.10, "steps": 50, "alpha": 0.005},
}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/protect", methods=["POST"])
def protect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if not file or not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    strength = request.form.get("strength", "balanced")
    if strength not in STRENGTH_PRESETS:
        strength = "balanced"

    params = STRENGTH_PRESETS[strength]
    image_bytes = file.read()

    try:
        from protect import protect_image
        protected = protect_image(
            image_bytes,
            epsilon=params["epsilon"],
            steps=params["steps"],
            alpha=params["alpha"],
        )
    except Exception as e:
        app.logger.exception("Protection failed")
        return jsonify({"error": f"Protection failed: {str(e)}"}), 500

    original_name = os.path.splitext(file.filename)[0]
    download_name = f"{original_name}_protected.png"

    return send_file(
        io.BytesIO(protected),
        mimetype="image/png",
        as_attachment=True,
        download_name=download_name,
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
