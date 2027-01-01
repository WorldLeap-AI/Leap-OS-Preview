"""Leap OS Preview public page on kt4 (0.0.0.0:18092). Serves the bilingual report, its styles, scripts, and local media."""
import os
from flask import Flask, abort, redirect, send_from_directory

SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site")
FILES = {"index.html": "text/html", "zh.html": "text/html", "css2": "text/css", "fonts.css": "text/css"}
FILES.update({
    "report.css": "text/css",
    "report.js": "text/javascript",
    "assets/WorldLeap.svg": "image/svg+xml",
    "assets/favicon.svg": "image/svg+xml",
})
MIME_BY_EXT = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
for root, _, names in os.walk(os.path.join(SITE, "assets"), followlinks=True):
    for n in names:
        ext = os.path.splitext(n)[1].lower()
        if ext in MIME_BY_EXT:
            FILES[os.path.relpath(os.path.join(root, n), SITE)] = MIME_BY_EXT[ext]

app = Flask(__name__, static_folder=None)


@app.get("/")
def index():
    return send_from_directory(SITE, "index.html", mimetype="text/html", max_age=0)


@app.get("/zh")
def index_zh():
    return send_from_directory(SITE, "zh.html", mimetype="text/html", max_age=0)


@app.get("/<path:name>")
def files(name):
    if name in ("index.html", "antigravity_version/antigravity_final.html"):
        return redirect("/", code=301)
    if name not in FILES:
        abort(404)
    return send_from_directory(SITE, name, mimetype=FILES[name], max_age=0)


@app.after_request
def headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Cache-Control"] = "no-cache"
    return resp
