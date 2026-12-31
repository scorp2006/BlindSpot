"""Logic tests; no GPU, camera or network needed.  Run: pytest"""
import base64
import json
import math
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from blindspot import brain, config
from blindspot.geometry import Odometry, align_to_gravity, apply, backproject, fit_floor, intrinsics
from blindspot.navigator import Navigator, plan
from blindspot.policy import Hazard, SpeechPolicy
from blindspot.world import ObjectMemory, SpaceMap, bearing, side


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def unit(*v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


def pose(x=0, z=0, deg=0):
    T = np.eye(4)
    a = math.radians(deg)
    T[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    T[0, 3], T[2, 3] = x, z
    return T


# --- speech rules -----------------------------------------------------------
def test_scene_goes_out_once_per_30s_and_only_without_obstacles():
    c = Clock(); p = SpeechPolicy(c); fired = []
    for _ in range(95):
        c.t += 1
        if p.scene_due(None):
            fired.append(c.t); p.scene_reply("A quiet hall.", p.epoch)
    assert len(fired) == 3 and fired[1] - fired[0] == 30
    c.t += 100
    assert not p.scene_due(Hazard("chair", 1.0))
    assert not p.scene_due(None, navigating=True)


def test_alerts_delay_the_scene_look_but_do_not_starve_it():
    c = Clock(); p = SpeechPolicy(c); fired = 0
    for i in range(120):
        c.t += 1
        if i % 10 == 0:
            p.alert(Hazard(f"thing{i}", 1.0))
        if p.scene_due(None):
            fired += 1; p.scene_reply("", p.epoch)
    assert fired >= 3


def test_vlm_speaks_only_when_a_second_check_agrees():
    def say(*replies):
        left = list(replies)
        return brain.look(None, call=lambda *a: left.pop(0)), left
    wave = '{"kind": "friendly", "sentence": "A child is waving at you."}'
    assert say('{"kind": "ordinary", "sentence": ""}')[0]["say"] == ""
    assert say(wave, '{"true": true, "needed": true}')[0]["say"] == "A child is waving at you."
    assert say(wave, '{"true": false, "needed": true}')[0]["say"] == ""
    assert say(wave, "I think so")[0]["say"] == "" and say("Nothing new to report.")[0]["say"] == ""
    c = Clock(); p = SpeechPolicy(c); p.alert(Hazard("person", 1.0))
    assert p.scene_reply("A person is waving at you.", p.epoch, "friendly")
    assert p.scene_reply("A person stands there.", p.epoch, "useful") is None


def test_alert_names_a_side_only_where_floor_was_seen():
    from blindspot.session import Session
    s = Session(None)
    s.map.grid = {(x, z): -3 for x in range(-12, -2) for z in range(0, 20)}
    assert s._way_out(pose(), 0.0, 1.0) == "left"
    s.map.grid.update({(-7, z): 4 for z in range(0, 20)})
    assert s._way_out(pose(), 0.0, 1.0) == ""
    assert Hazard("chair", 0.5, way="left").text() == "Stop! A chair ahead. Your left looks clear."


def test_a_moved_object_can_still_be_saved():
    c = Clock(); m = ObjectMemory(c)
    d = lambda x: NS(label="bag", pos=np.array([x, 0, 1.0]), emb=unit(1, 0), box=(0, 0, 5, 5))
    for _ in range(3):
        m.observe([d(0)])
    c.t += 5; m.observe([d(3)])
    assert m.things[0].moved is True and json.dumps(m.things[0].moved)


def test_alert_cancels_reply_in_flight_and_vlm_stays_off_the_topic():
    c = Clock(); p = SpeechPolicy(c)
    c.t += 31
    assert p.scene_due(None)
    epoch = p.epoch
    assert "chair" in p.alert(Hazard("chair", 1.2))
    assert p.scene_reply("You are in an office.", epoch) is None
    assert p.scene_reply("There is a chair ahead. A window is open.", p.epoch) == "A window is open."
    assert "chair" in p.handled()


def test_alert_is_not_repeated_unless_much_closer_or_gone():
    c = Clock(); p = SpeechPolicy(c)
    assert p.alert(Hazard("chair", 1.3))
    for _ in range(60):
        c.t += 1
        assert p.alert(Hazard("chair", 1.2)) is None
    assert p.alert(Hazard("chair", 0.6)).startswith("Stop!")
    c.t += config.ALERT_FORGET_S + 1
    assert p.alert(Hazard("chair", 1.3))


# --- requests ---------------------------------------------------------------
@pytest.mark.parametrize("text,want", [
    ("Where is my bag?", ("where", "bag")), ("where did I leave my phone", ("where", "phone")),
    ("Take me to the door please", ("go", "door")), ("remember this as the exit", ("remember", "exit")),
    ("take me back", ("back", "")), ("stop navigation", ("stop", "")), ("stop", ("stop", "")),
    ("where am I", (None, "")), ("what am I holding", (None, "")), ("read this sign", (None, "")),
    ("is this a bus stop", (None, ""))])
def test_intents(text, want):
    assert brain.intent(text) == want


# --- object memory ----------------------------------------------------------
def obs(label, pos, emb):
    return NS(label=label, pos=np.array(pos, float), emb=emb, box=(0, 0, 10, 10))


def test_memory_keeps_identity_and_notices_a_move():
    c = Clock(); m = ObjectMemory(c); red, blue = unit(1, 0, 0), unit(0, 1, 0)
    for _ in range(4):
        c.t += 0.3
        m.observe([obs("cup", (0, 1, 2), red), obs("cup", (0.3, 1, 2), blue)])
    a, b = m.known()
    c.t += 60
    got = m.observe([obs("cup", (4, 1, 4), red)])[0]
    assert got is a and a.moved and not b.moved and len(m.known()) == 2
    assert m.find("mug") is a


def test_memory_does_not_guess_between_lookalikes():
    c = Clock(); m = ObjectMemory(c); e = unit(1, 0, 0)
    for _ in range(4):
        c.t += 0.3
        m.observe([obs("chair", (0, 1, 1), e), obs("chair", (3, 1, 1), e)])
    c.t += 60
    assert m.observe([obs("chair", (0, 1, 8), e)]) == [None]
    assert len(m.known()) == 2


# --- geometry ---------------------------------------------------------------
def test_directions():
    assert side(bearing(pose(), (0, 0, 3))) == "straight ahead"
    assert side(bearing(pose(), (3, 0, 0))) == "on your right"
    assert side(bearing(pose(deg=90), (0, 0, 3))) == "on your left"
    assert side(bearing(pose(), (0, 0, -3))) == "behind you"


def test_floor_found_with_a_tilted_phone():
    K = intrinsics(480, 640)
    tilt = math.radians(25); down = np.array([0, math.cos(tilt), math.sin(tilt)])
    v, u = np.mgrid[0:640, 0:480]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    dn = rays @ down
    depth = np.where(dn > 0.15, 1.3 / np.maximum(dn, 0.15), 8.0)
    n, d = fit_floor(depth, K)
    assert abs(d - 1.3) < 0.05 and n @ down > 0.995
    assert np.allclose(align_to_gravity(n) @ n, [0, 1, 0], atol=1e-6)


def test_odometry_follows_a_sideways_walk_and_recovers():
    rng = np.random.default_rng(1); K = intrinsics(640, 480)
    wall = cv2.resize(rng.integers(0, 255, (120, 240), np.uint8), (1920, 960), interpolation=cv2.INTER_CUBIC)
    z = 2.5; f = K[0, 0]; depth = np.full((480, 640), z)

    def shot(x):
        px = 600 + x * f / z
        return cv2.warpAffine(wall, np.float32([[1, 0, -px], [0, 1, -200]]), (640, 480))
    o = Odometry(K)
    for x in np.arange(0, 1.01, 0.1):
        ok, _ = o.update(shot(x), depth)
        assert ok
    assert np.allclose(o.T[:3, 3], [1, 0, 0], atol=0.08)
    for _ in range(3):
        assert not o.update(np.zeros((480, 640), np.uint8), depth)[0]
    assert o.update(shot(0.1), depth)[0] and abs(o.T[0, 3] - 0.1) < 0.08


# --- map and navigation -----------------------------------------------------
def room_with_wall():
    s = SpaceMap()
    s.grid.update({(x, z): -3 for x in range(-20, 21) for z in range(-5, 45)})
    s.grid.update({(x, 20): 5 for x in range(-20, 8)})     # gap on the right
    return s


def test_map_separates_floor_from_obstacles():
    s = SpaceMap(); s.floor_y = 1.3
    g = np.random.default_rng(0).uniform(0, 1, (4000, 2))
    floor = np.stack([g[:, 0], np.full(4000, 1.3), g[:, 1]], 1)
    box = np.stack([g[:, 0] + 2, np.full(4000, 0.8), g[:, 1]], 1)
    for _ in range(3):
        s.add(np.vstack([floor, box]), np.zeros((8000, 3), np.uint8))
    assert (5, 5) in s.free() and (25, 5) in s.blocked()


def test_route_goes_round_the_wall_with_clearance():
    s = room_with_wall()
    path = plan((0, 0, 0), (0, 0, 4), s.blocked(), s.free())
    assert path and path[-1] == (0, 40)
    assert min(math.dist(c, w) for c in path for w in s.blocked()) > 3


def test_guidance_walks_the_user_to_the_target():
    c = Clock(); n = Navigator(c); s = room_with_wall(); n.start("door", (0, 0, 4))
    x = z = deg = 0.0; heard = []
    for _ in range(400):
        c.t += 0.5
        T = pose(x, z, deg); text = n.update(T, True, s)
        if text:
            heard.append(text)
        if not n.active:
            break
        if n._last == "fwd":
            x += 0.25 * math.sin(math.radians(deg)); z += 0.25 * math.cos(math.radians(deg))
        elif "right" in n._last or n._last == "around":
            deg += 15
        elif "left" in n._last:
            deg -= 15
        assert (math.floor(x / .1), math.floor(z / .1)) not in s.blocked()
    assert heard[-1].startswith("You have arrived") and any("Turn" in h for h in heard)


def test_navigation_tells_user_to_stop_when_tracking_is_lost():
    c = Clock(); n = Navigator(c); n.start("door", (0, 0, 4)); said = []
    for _ in range(8):
        c.t += 0.5; said.append(n.update(pose(), False, SpaceMap()))
    assert any(t and t.startswith("Please stop") for t in said)


# --- the whole app over HTTP, with stand-ins for the GPU models --------------
def test_app_end_to_end(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from blindspot import server
    from blindspot.runs import Runs
    from blindspot.session import Session
    K = intrinsics(480, 640); rng = np.random.default_rng(0)
    v = np.mgrid[0:640, 0:480][0]
    depth = np.minimum(1.3 * K[1, 1] / np.maximum(v - K[1, 2], 1), 3.0)   # floor, then a wall
    picture = cv2.resize(rng.integers(0, 255, (160, 120, 3), np.uint8), (480, 640))
    monkeypatch.setattr(server, "session", Session(lambda img: ([], depth.copy()), ask=lambda *a: "A blank wall.", runs=Runs(tmp_path)))
    monkeypatch.setattr(server, "RUNS", server.session.runs)
    jpg = cv2.imencode(".jpg", picture)[1].tobytes()
    with TestClient(server.app) as c:
        assert c.get("/state").status_code == 403 and c.post("/frame", content=jpg).status_code == 403
        assert c.get(f"/state?k={server.KEY}").status_code == 200
        assert c.post("/frame", content=b"junk").status_code == 400
        for _ in range(4):
            assert c.post("/frame", content=jpg).json()["tracked"]
        cloud, state = np.frombuffer(c.get("/cloud").content, np.int32).reshape(-1, 4), c.get("/state").json()
        assert len(cloud) > 400 and abs(np.percentile(cloud[:, 1], 5) * state["voxel"]) < 0.1
        assert len(c.get(f"/cloud?since={len(cloud) - 5}").content) == 5 * 16
        assert state["live"] and abs(state["pose"][1] - 1.3) < 0.1
        assert c.get("/view.jpg").content[:2] == b"\xff\xd8"
        said = c.post("/ask", json={"text": "remember this as the door"}).json()["speak"]
        assert not said[0]["audio"] or base64.b64decode(said[0]["audio"])[0] == 0xff     # MP3, or none without Windows
        assert "door" in said[0]["text"] and c.get("/state").json()["things"][0]["place"]
        run = c.post("/reset").json()["run"]            # the finished run is kept, with its log
        assert [r["id"] for r in c.get("/runs").json()] == [run]
        assert c.get(f"/state?run={run}").json()["things"][0]["label"] == "door"
        assert c.get(f"/cloud?run={run}").content[:len(cloud) * 16] == cloud.tobytes()
        assert c.get(f"/view.jpg?run={run}").content[:2] == b"\xff\xd8"
        events = [json.loads(x)["event"] for x in (tmp_path / run / "log.jsonl").read_text("utf-8").splitlines()]
        assert {"frame", "question", "say", "end"} <= set(events)
        assert c.get("/state?run=../../blindspot").status_code == 404
        assert c.post("/reset").json()["run"] is None   # nothing new to save
        assert c.get("/cloud").content == b"" and c.get("/state").json()["things"] == []


def test_next_obstacle_after_a_close_one_still_warns():
    c = Clock(); p = SpeechPolicy(c)
    assert p.alert(Hazard("obstacle", 1.3))
    assert p.alert(Hazard("obstacle", 0.6)).startswith("Stop!")
    assert p.alert(Hazard("obstacle", 1.3)) is None         # no chatter on backing off
    assert p.alert(Hazard("obstacle", 0.65)).startswith("Stop!")


def test_route_keeps_its_distance_but_still_uses_a_doorway():
    free = {(x, z) for x in range(-20, 21) for z in range(0, 31)}
    post = {(0, 15)}
    path = plan((0.05, 0, 0.05), (0.05, 0, 3.0), post, free)
    assert min(math.dist(c, (0, 15)) for c in path) > 5
    wall = {(x, 15) for x in range(-20, 21) if abs(x) > 4}      # a 0.9 m door
    path = plan((0.05, 0, 0.05), (0.05, 0, 3.0), wall, free)
    assert path and all(abs(x) <= 4 for x, z in path if z == 15)
