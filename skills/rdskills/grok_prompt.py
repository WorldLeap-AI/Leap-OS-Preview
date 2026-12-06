"""Optional phrases for SAM 3, from a Grok look at the head image.

SAM 3 in this library takes text, so the call returns short noun phrases, not pixel points. Off unless
both XAI_API_KEY and RDSK_GROK=1 are set. Any failure returns [] and the caller keeps its own phrases.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request

import cv2
import numpy as np

URL = "https://api.x.ai/v1/chat/completions"
MODEL = os.environ.get("RDSK_GROK_MODEL", "grok-4.7")
TIMEOUT = float(os.environ.get("RDSK_GROK_TIMEOUT", "20"))
ASK = (
    "This is a robot head-camera photo of a table. One object is named by this phrase: {phrase}. "
    "Reply with JSON only, of the form {{\"prompts\": [\"...\"]}}. "
    "Give one to three short English noun phrases, at most six words each, that a text segmenter can use to find that same object. "
    "Name the object, not the place and not the other things. No markdown."
)


def enabled():
    return os.environ.get("RDSK_GROK", "0") == "1" and bool(os.environ.get("XAI_API_KEY"))


def merge(extra, base, limit=3):
    """Phrases from the call, then the caller's own list. The caller's last entry stays last."""
    have = {" ".join(str(p).split()).lower() for p in base}
    front, seen = [], set()
    for p in extra or []:
        t = " ".join(str(p).split())
        k = t.lower()
        if not t or k in have or k in seen:
            continue
        seen.add(k)
        front.append(t)
        if len(front) >= limit:
            break
    return front + list(base)


def phrases_from(text):
    """The prompts array of a model reply, or []."""
    if not text:
        return []
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
    items = data.get("prompts") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    out = []
    for p in items:
        if not isinstance(p, str):
            continue
        t = " ".join(p.split())
        if not t or len(t) > 60 or len(t.split()) > 6:
            continue
        out.append(t)
    return out


def _jpeg(rgb, side=768):
    im = np.asarray(rgb)
    if im.ndim != 3 or im.shape[2] < 3:
        raise ValueError("head image is not RGB")
    im = np.ascontiguousarray(im[:, :, :3])
    h, w = im.shape[:2]
    m = max(h, w)
    if m > side:
        s = side / m
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _reply_text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""


def phrases(rgb, phrase, timeout=None):
    """-> [str]. [] when the call is off or fails. Safe to run on the CPU worker."""
    if not enabled():
        return []
    phrase = " ".join(str(phrase).split())
    if not phrase:
        return []
    try:
        body = json.dumps({
            "model": MODEL,
            "temperature": 0,
            "reasoning_effort": "low",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg(rgb), "detail": "high"}},
                    {"type": "text", "text": ASK.format(phrase=phrase)},
                ],
            }],
        }).encode("utf-8")
        req = urllib.request.Request(
            URL, data=body,
            headers={"Authorization": "Bearer " + os.environ["XAI_API_KEY"], "Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(req, timeout=TIMEOUT if timeout is None else timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = _reply_text(payload["choices"][0]["message"])
        out = phrases_from(text)
        if not out:
            print(f"[grok] no phrases in reply: {text[:180]!r}", flush=True)
        return out
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as e:
        print(f"[grok] {type(e).__name__}: {e}", flush=True)
        return []
