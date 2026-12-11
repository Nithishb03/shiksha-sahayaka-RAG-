"""Security helpers for protected PDF ingestion."""
import hmac
import os
import tempfile
from contextlib import contextmanager
from functools import wraps
from flask import current_app, jsonify, request, session
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"pdf"}

def require_ingest_auth(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        expected = current_app.config.get("INGEST_API_KEY", "")
        supplied = request.headers.get("X-API-Key", "")
        key_ok = bool(expected and supplied and hmac.compare_digest(supplied.encode(), expected.encode()))
        if not (key_ok or session.get("is_admin") is True):
            return jsonify({"error": "Authentication required."}), 401
        return view(*args, **kwargs)
    return wrapped

def is_allowed_file(filename):
    return bool(filename and "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS)

@contextmanager
def temporary_upload(file_storage):
    filename = secure_filename(file_storage.filename or "")
    if not filename or not is_allowed_file(filename):
        raise ValueError("Only PDF files are allowed.")
    fd, path = tempfile.mkstemp(prefix="shiksha-", suffix=".pdf", dir=current_app.config["UPLOAD_FOLDER"])
    os.close(fd)
    try:
        file_storage.save(path)
        yield path, filename
    finally:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
