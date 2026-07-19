"""
PixelHumanizr Ultra — Flask API Server
Routes under /api/ — matches the artifact.toml proxy path.
"""

import os
import base64
import uuid
import threading
import io
import json
import time
from datetime import datetime

from flask import Flask, request, jsonify, g
from flask_cors import CORS
import psycopg2
import psycopg2.extras
from PIL import Image

from humanizer import HumanizerPipeline


# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app, origins="*", supports_credentials=True)

PORT = int(os.environ.get("PORT", 8080))
DATABASE_URL = os.environ.get("DATABASE_URL")

# In-memory job store (jobs are short-lived; worker thread updates these)
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# Database helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_db():
    """Return (or create) a per-request DB connection."""
    if not hasattr(g, "db_conn") or g.db_conn.closed:
        g.db_conn = psycopg2.connect(DATABASE_URL, cursor_factory=psycopg2.extras.RealDictCursor)
    return g.db_conn


@app.teardown_appcontext
def close_db(exc):
    conn = getattr(g, "db_conn", None)
    if conn and not conn.closed:
        conn.close()


def init_db():
    """Create tables if they don't exist."""
    if not DATABASE_URL:
        print("[db] DATABASE_URL not set — skipping DB init")
        return
    try:
        conn = psycopg2.connect(DATABASE_URL, cursor_factory=psycopg2.extras.RealDictCursor)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS gallery_items (
                id            SERIAL PRIMARY KEY,
                filename      TEXT NOT NULL,
                result_image  TEXT NOT NULL,
                original_image TEXT,
                settings      JSONB,
                width         INTEGER NOT NULL DEFAULT 0,
                height        INTEGER NOT NULL DEFAULT 0,
                created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        conn.commit()
        cur.close()
        conn.close()
        print("[db] Tables ready")
    except Exception as e:
        print(f"[db] Init error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/healthz", methods=["GET"])
def health_check():
    return jsonify({"status": "ok"}), 200


# ─────────────────────────────────────────────────────────────────────────────
# Humanize
# ─────────────────────────────────────────────────────────────────────────────

def _run_humanize_job(job_id: str, image_bytes: bytes, settings: dict):
    """Worker: runs the humanization pipeline in a background thread."""

    def set_progress(pct: int):
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["progressPercent"] = pct

    def append_log(msg: str):
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["processingLog"].append(msg)

    try:
        with _jobs_lock:
            _jobs[job_id]["status"] = "processing"

        pil_image = Image.open(io.BytesIO(image_bytes))
        pil_image.load()

        pipeline = HumanizerPipeline(settings)
        result_image = pipeline.process(pil_image, progress_callback=set_progress)

        for msg in pipeline.log:
            append_log(msg)

        # Encode result as base64 PNG
        buf = io.BytesIO()
        result_image.save(buf, format="PNG", compress_level=3)
        result_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["resultImageData"] = result_b64
            _jobs[job_id]["progressPercent"] = 100

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["errorMessage"] = str(e)
            _jobs[job_id]["processingLog"].append(f"ERROR: {e}")
        print(f"[job {job_id}] Error: {tb}")


@app.route("/api/humanize", methods=["POST"])
def submit_humanize():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    image_data = data.get("imageData")
    if not image_data:
        return jsonify({"error": "imageData is required"}), 400

    # Strip data-URI prefix if present (e.g. "data:image/png;base64,...")
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(image_data)
    except Exception:
        return jsonify({"error": "imageData is not valid base64"}), 400

    # Validate it's actually an image
    try:
        test_img = Image.open(io.BytesIO(image_bytes))
        test_img.verify()
    except Exception:
        return jsonify({"error": "imageData is not a valid image"}), 400

    settings = data.get("settings", {})
    if not isinstance(settings, dict):
        settings = {}

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "jobId": job_id,
            "status": "pending",
            "progressPercent": 0,
            "resultImageData": None,
            "errorMessage": None,
            "processingLog": [],
        }

    # Run in a background thread so the response returns immediately
    t = threading.Thread(
        target=_run_humanize_job,
        args=(job_id, image_bytes, settings),
        daemon=True,
    )
    t.start()

    with _jobs_lock:
        job = dict(_jobs[job_id])

    return jsonify(job), 200


# ─────────────────────────────────────────────────────────────────────────────
# Jobs
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/jobs/<job_id>", methods=["GET"])
def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)

    if not job:
        return jsonify({"error": "Job not found"}), 404

    return jsonify(dict(job)), 200


# ─────────────────────────────────────────────────────────────────────────────
# Gallery
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/gallery", methods=["GET"])
def list_gallery():
    if not DATABASE_URL:
        return jsonify([]), 200
    try:
        cur = get_db().cursor()
        cur.execute(
            "SELECT * FROM gallery_items ORDER BY created_at DESC"
        )
        rows = cur.fetchall()
        items = []
        for row in rows:
            items.append(_format_gallery_item(row))
        return jsonify(items), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/gallery", methods=["POST"])
def save_gallery_item():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    filename = data.get("filename", "humanized.png")
    result_b64 = data.get("resultImageData")
    if not result_b64:
        return jsonify({"error": "resultImageData is required"}), 400

    original_b64 = data.get("originalImageData")
    settings = data.get("settings", {})
    width = data.get("width", 0)
    height = data.get("height", 0)

    if not DATABASE_URL:
        # Return a mock response when DB is not available
        return jsonify({
            "id": 1,
            "filename": filename,
            "createdAt": datetime.utcnow().isoformat(),
            "resultImageData": result_b64,
            "originalImageData": original_b64,
            "settings": settings,
            "width": width,
            "height": height,
        }), 201

    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO gallery_items
                (filename, result_image, original_image, settings, width, height)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                filename,
                result_b64,
                original_b64,
                json.dumps(settings),
                width,
                height,
            ),
        )
        conn.commit()
        row = cur.fetchone()
        return jsonify(_format_gallery_item(row)), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/gallery/<int:item_id>", methods=["GET"])
def get_gallery_item(item_id: int):
    if not DATABASE_URL:
        return jsonify({"error": "Not found"}), 404
    try:
        cur = get_db().cursor()
        cur.execute("SELECT * FROM gallery_items WHERE id = %s", (item_id,))
        row = cur.fetchone()
        if not row:
            return jsonify({"error": "Not found"}), 404
        return jsonify(_format_gallery_item(row)), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/gallery/<int:item_id>", methods=["DELETE"])
def delete_gallery_item(item_id: int):
    if not DATABASE_URL:
        return jsonify({"error": "Not found"}), 404
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("DELETE FROM gallery_items WHERE id = %s RETURNING id", (item_id,))
        conn.commit()
        deleted = cur.fetchone()
        if not deleted:
            return jsonify({"error": "Not found"}), 404
        return jsonify({"error": ""}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _format_gallery_item(row: dict) -> dict:
    settings = row.get("settings") or {}
    if isinstance(settings, str):
        try:
            settings = json.loads(settings)
        except Exception:
            settings = {}
    return {
        "id": row["id"],
        "filename": row["filename"],
        "createdAt": row["created_at"].isoformat() if hasattr(row["created_at"], "isoformat") else str(row["created_at"]),
        "resultImageData": row["result_image"],
        "originalImageData": row.get("original_image"),
        "settings": settings,
        "width": row.get("width", 0),
        "height": row.get("height", 0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    print(f"[server] PixelHumanizr Ultra API listening on port {PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
