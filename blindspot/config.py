"""Settings. Override any of them with an environment variable or a .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_env = ROOT / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8-sig").splitlines():
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))


def _f(name, default):
    return float(os.getenv(f"BLINDSPOT_{name}", default))


# --- cloud VLM (Nebius Token Factory, OpenAI-compatible) ---
VLM_URL = os.getenv("BLINDSPOT_VLM_URL", "https://api.tokenfactory.nebius.com/v1/chat/completions")
VLM_MODEL = os.getenv("BLINDSPOT_VLM_MODEL", "Qwen/Qwen3.8-27B")
VLM_KEY = os.getenv("NEBIUS_API_KEY", "")
VLM_TIMEOUT = _f("VLM_TIMEOUT", 20)

# --- local models ---
YOLO_MODEL = os.getenv("BLINDSPOT_YOLO", str(ROOT / "yolo11s-seg.pt"))
DEPTH_MODEL = os.getenv("BLINDSPOT_DEPTH", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
EMBED_MODEL = os.getenv("BLINDSPOT_EMBED", "facebook/dinov2-small")
YOLO_CONF = _f("YOLO_CONF", 0.4)

# --- calibration: monocular depth and phone lenses vary, so tune these ---
LONG_SIDE_FOV_DEG = _f("FOV", 65)       # field of view along the image's long side
DEPTH_SCALE = _f("DEPTH_SCALE", 1.0)    # multiply if distances read short or long
CAMERA_HEIGHT_M = _f("CAMERA_HEIGHT", 1.3)  # used only until the floor is found

# --- speech rules ---
SCENE_EVERY_S = _f("SCENE_EVERY", 30)       # one unprompted VLM frame per this long
ALERT_FORGET_S = _f("ALERT_FORGET", 15)     # re-alert only after it was gone this long
HANDLED_S = _f("HANDLED", 60)               # VLM may not mention an alerted object
OBSTACLE_M = _f("OBSTACLE_M", 1.4)
CORRIDOR_HALF_M = _f("CORRIDOR_HALF", 0.35)
STEP_M = _f("STEP_M", 0.7)
IDLE_RESET_S = _f("IDLE_RESET", 10)         # phone gone this long: clear the session
