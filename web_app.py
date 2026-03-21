from flask import Flask, render_template, request, jsonify, send_file
import base64
import os
import tempfile
from pathlib import Path

import cv2
import requests
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB

# Vercel functions can write only to a temp location.
default_upload_folder = BASE_DIR / "uploads"
if os.environ.get("VERCEL"):
    default_upload_folder = Path(tempfile.gettempdir()) / "uploads"

app.config["UPLOAD_FOLDER"] = os.environ.get("UPLOAD_FOLDER", str(default_upload_folder))
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Cloud inference endpoint (API-only deployment)
API_URL = "https://predict-69bd6fb855916133641c-dproatj77a-el.a.run.app/predict"
API_HEADERS = {"Authorization": "Bearer ul_2cc7a00c6d28447e27fadb24be459a2f9847bf90"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "status": "ready",
        "mode": "api-only",
        "default_model": "ultralytics",
    })


@app.route("/api/detect", methods=["POST"])
def detect():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        if not file or file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        conf = float(request.form.get("conf", 0.5))
        conf = max(0.0, min(conf, 1.0))

        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(upload_path)

        with open(upload_path, "rb") as image_file:
            files = {"file": image_file}
            params = {"conf": f"{conf:.2f}", "iou": "0.7", "imgsz": "640"}
            response = requests.post(
                API_URL,
                headers=API_HEADERS,
                data=params,
                files=files,
                timeout=30,
            )
            response.raise_for_status()

        payload = response.json()
        images = payload.get("images", []) if isinstance(payload, dict) else []
        if not images:
            return jsonify({"error": "No detections returned by API"}), 400

        api_results = images[0].get("results", []) or []

        detections = []
        image = cv2.imread(upload_path)

        for item in api_results:
            box = item.get("box", {})
            x1 = int(box.get("x1", 0))
            y1 = int(box.get("y1", 0))
            x2 = int(box.get("x2", 0))
            y2 = int(box.get("y2", 0))
            cls_name = item.get("name", "Unknown")
            score = float(item.get("confidence", 0.0))

            detections.append(
                {
                    "class": cls_name,
                    "confidence": round(score, 4),
                    "bbox": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    },
                }
            )

            if image is not None:
                cv2.rectangle(image, (x1, y1), (x2, y2), (38, 190, 124), 2)
                label = f"{cls_name} {score:.2f}"
                cv2.putText(
                    image,
                    label,
                    (x1, max(y1 - 8, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (38, 190, 124),
                    2,
                )

        img_base64 = None
        if image is not None:
            result_filename = f"results_{Path(filename).stem}.jpg"
            result_path = os.path.join(app.config["UPLOAD_FOLDER"], result_filename)
            cv2.imwrite(result_path, image)

            ok, buffer = cv2.imencode(".jpg", image)
            if ok:
                img_base64 = base64.b64encode(buffer).decode("utf-8")

        return jsonify(
            {
                "success": True,
                "detections": detections,
                "count": len(detections),
                "image": f"data:image/jpeg;base64,{img_base64}" if img_base64 else None,
                "original_image": f"/uploads/{filename}",
                "model": "ultralytics",
            }
        )

    except requests.exceptions.RequestException as exc:
        return jsonify({"error": f"API Error: {str(exc)}"}), 500
    except ValueError:
        return jsonify({"error": "Invalid confidence value"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_file(os.path.join(app.config["UPLOAD_FOLDER"], filename))


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
