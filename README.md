# BlindSpot v2

BlindSpot turns a phone or tablet camera into a guide for blind people. It warns about obstacles, remembers where things are, and talks you to them.

- **Warns first.** Anything in your walking path, including things at head height that a cane misses, triggers a spoken alert. Alerts are computed on the laptop and never wait for the cloud.
- **Remembers objects.** "Where is my bag?" → "I saw your bag 2 minutes ago, about 4 steps away, on your left."
- **Guides you.** "Take me to the chair", "remember this as the door", "take me back". It plans a route around obstacles and speaks each turn.
- **Answers questions.** "What does this sign say?" goes to a cloud vision model with the current frame.
- **Knows when to be quiet.** An alert cuts off any other speech, the same obstacle is not announced again and again, and it speaks up on its own only when something matters. Every 30 seconds one frame goes to the vision model, which looks for danger, someone in distress, a friendly moment or something useful. A second check must agree before anything is spoken.

> BlindSpot is a prototype. It has not been tested with blind users and does not replace a cane, a guide dog or a sighted guide.

## How it works

```
phone camera ──JPEG──▶ laptop GPU
                         ├─ YOLO11 segmentation     what is there
                         ├─ Depth Anything V2       how far, in metres
                         ├─ ORB + PnP odometry      where the camera is
                         ├─ voxel map + floor grid  live 3D reconstruction
                         ├─ object memory (DINOv2)  which object is which
                         ├─ A* route planner        turn-by-turn directions
                         ├─ speech rules            who may speak, and when
                         └─ Windows voice           speech, sent to the phone as MP3
                                  │
             one frame per 30 s, or per question
                                  ▼
                       cloud VLM (Qwen on Nebius)
```

The dashboard shows the 3D map being built, the remembered objects, the route and the conversation.

## Run it

You need Python 3.11 and an NVIDIA GPU. It was developed on an RTX 5060 Laptop with 8 GB.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
copy .env.example .env
python -m blindspot.server
```

Put your Nebius key in `.env`. Without it, everything except descriptions and open questions still works. Model weights download on the first run.

The server prints a dashboard link and a phone link, both with an access key. Phones only allow the camera over HTTPS, so in a second terminal run `ngrok http 8000` and open `https://<ngrok address>/phone?k=<key>` on the phone.

Each run is saved in `runs/` on the laptop: the 3D map, the remembered objects, the last camera image and `log.jsonl`, a line-by-line log. Open them under **Past runs** on the dashboard, or delete the folder to remove them. Git ignores it.

Run the tests with `pytest`.

## Limits

- Distance comes from one camera, so it is an estimate. Calibrate with `BLINDSPOT_DEPTH_SCALE` and `BLINDSPOT_FOV`.
- Position drifts on long walks, because there is no loop closure. The map lasts for one session.
- It recognises the 80 COCO object types. Doors are not among them, so save them as places.
- The laptop voice needs Windows. Elsewhere the phone uses its own.
- A connection drop stops the alerts. The phone says so out loud.

## Built during hackmas, and what came before

BlindSpot v1 existed before this hackathon. It is in this repository's history up to commit `121249b`. This section discloses the reuse, as the Devfolio Code of Conduct asks.

| | |
|---|---|
| **Carried over from v1** | The idea; the phone, laptop and cloud VLM split; YOLO for detection; the wake word; the overall phone and dashboard concept. Some prompt wording is adapted from v1. |
| **New in v2** | Metric depth, camera tracking, 3D reconstruction, object memory, navigation, depth-based and head-height alerts, saved places, the speech rules, access keys, saved runs and the tests. The v1 source files were removed and the code was rewritten. |

v2 was written with Claude Code as an AI coding assistant.

## Credits

- [REMIND](https://github.com/cvar-vision-dl/remind-reid-tracker) (Diaz-Pereda et al., arXiv 2607.09267) inspired the object memory. This is our own simplified version, not their code.
- [LingBot-Map](https://github.com/Robbyant/lingbot-map) inspired the live reconstruction. It is not used here.
- [YOLO11](https://github.com/ultralytics/ultralytics), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [DINOv2](https://github.com/facebookresearch/dinov2), [three.js](https://threejs.org)
