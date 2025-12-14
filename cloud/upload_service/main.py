import os
import json
import time
from typing import Optional

from flask import Flask, request, jsonify


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required env var: {name}")
    return value


app = Flask(__name__)

@app.after_request
def add_cors_headers(resp):
    # GitHub Pages (and other public hosts) will call this service cross-origin.
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS, GET"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Upload-Token"
    return resp


@app.get("/healthz")
def healthz():
    return "ok", 200


@app.route("/save", methods=["POST", "OPTIONS"])
def save():
    """
    Accepts JSON:
      - filename: str (optional)
      - content: str (CSV content)
      - folder: str (optional prefix under bucket)

    Writes to: gs://$GCS_BUCKET/$GCS_PREFIX/$folder/$filename
    """
    if request.method == "OPTIONS":
        return ("", 204)

    token = os.environ.get("UPLOAD_TOKEN", "")
    if token:
        got = request.headers.get("X-Upload-Token", "")
        if got != token:
            return jsonify({"error": "unauthorized"}), 401

    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "invalid json"}), 400

    content = payload.get("content", "")
    if not isinstance(content, str) or not content.strip():
        return jsonify({"error": "missing content"}), 400

    filename = payload.get("filename") or f"Reach_{int(time.time() * 1000)}.csv"
    if not isinstance(filename, str):
        return jsonify({"error": "invalid filename"}), 400
    filename = os.path.basename(filename)

    folder = payload.get("folder") or ""
    if not isinstance(folder, str):
        return jsonify({"error": "invalid folder"}), 400
    folder = os.path.basename(folder)

    bucket_name = _require_env("GCS_BUCKET")
    prefix = os.environ.get("GCS_PREFIX", "trajectories").strip("/")

    object_path_parts = [p for p in [prefix, folder, filename] if p]
    object_path = "/".join(object_path_parts)

    try:
        from google.cloud import storage
    except Exception as e:
        return jsonify({"error": f"missing google-cloud-storage dependency: {e}"}), 500

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(object_path)
    blob.upload_from_string(content, content_type="text/csv; charset=utf-8")

    return jsonify({"status": "success", "gcs_uri": f"gs://{bucket_name}/{object_path}"}), 200


if __name__ == "__main__":
    # For local dev: `python main.py` then POST to http://localhost:8080/save
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
