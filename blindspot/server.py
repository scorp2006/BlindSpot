"""Web server. The phone or iPad is the eyes and voice; this laptop is the brain.

    python -m blindspot.server
    ngrok http 8000            # phones only allow the camera over https

Every request needs the access key printed at startup, because the public ngrok
address would otherwise expose the camera view and spend VLM credit.
"""
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response

from blindspot.session import Session

STATIC = Path(__file__).parent / "static"
KEY = os.getenv("BLINDSPOT_ACCESS_KEY") or secrets.token_urlsafe(8)
PORT = int(os.getenv("PORT", "8000"))
MAX_FRAME = 3_000_000
session = None


@asynccontextmanager
async def lifespan(_app):
    global session
    if session is None:
        from blindspot.perception import Perception
        print("[server] loading models (the first run downloads them)...")
        session = Session(Perception())
    print(f"\n  Dashboard: http://localhost:{PORT}/dashboard?k={KEY}"
          f"\n  Phone:     https://<your-ngrok-address>/phone?k={KEY}\n", flush=True)
    yield


app = FastAPI(title="BlindSpot v2", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def guard(request: Request, call_next):
    given = request.query_params.get("k") or request.cookies.get("bk") or ""
    if request.url.path != "/health" and not secrets.compare_digest(given.encode(), KEY.encode()):
        return JSONResponse({"error": "open the link with ?k=... printed by the server"}, 403)
    resp = await call_next(request)
    if "k" in request.query_params:
        resp.set_cookie("bk", KEY, httponly=True, samesite="strict")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/frame")
async def frame(request: Request):
    """Body: one JPEG. Reply: whatever should be spoken now."""
    raw = await request.body()
    if not raw or len(raw) > MAX_FRAME:
        return JSONResponse({"error": "expected a JPEG under 3 MB"}, 400)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 100:
        return JSONResponse({"error": "not a usable image"}, 400)
    s = 640 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    await run_in_threadpool(session.on_frame, img)
    return {"speak": session.drain(), "tracked": session.tracked, "nav": session.nav.name}


@app.post("/ask")
async def ask(request: Request):
    text = str((await request.json()).get("text", "")).strip()[:300]
    if text:
        await run_in_threadpool(session.on_question, text)
    return {"speak": session.drain()}


@app.post("/reset")
def reset():
    session.reset()
    return {"ok": True}


@app.get("/state")
def state():
    return session.state()


@app.get("/cloud")
def cloud(since: int = 0):
    return Response(session.cloud(max(0, since)), media_type="application/octet-stream")


@app.get("/view.jpg")
def view():
    jpg = session.view()
    return Response(jpg, media_type="image/jpeg") if jpg else Response(status_code=204)


@app.get("/phone")
def phone():
    return FileResponse(STATIC / "phone.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(STATIC / "dashboard.html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
