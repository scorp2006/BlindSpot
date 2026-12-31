"""One user's session: turns camera frames and requests into speech."""
import threading
import time

import cv2
import numpy as np

from blindspot import brain, config
from blindspot.geometry import (Odometry, align_to_gravity, apply, backproject, clean_edges, fit_floor,
                                intrinsics, yaw)
from blindspot.navigator import Navigator
from blindspot.policy import Hazard, SpeechPolicy
from blindspot.world import CELL, MOVING, VOXEL, ObjectMemory, SpaceMap, bearing, flat_distance, side, steps


def ago(s):
    if s < 8:
        return "right now"
    if s < 90:
        return f"{round(s / 10) * 10} seconds ago"
    return f"{round(s / 60)} minutes ago"


class Session:
    def __init__(self, perceive, ask=brain.ask, look=brain.look, clock=time.time, runs=None):
        self.perceive, self.ask_vlm, self.look, self.clock = perceive, ask, look, clock
        self.runs, self.frames = runs, 0
        self.lock = threading.RLock()
        self.reset()

    def note(self, event, **data):
        if self.runs and self.frames:
            try:
                self.runs.note(event, **data)
            except Exception as e:      # a full disk must not stop the warnings
                print(f"[runs] {type(e).__name__}: {e}")

    def _save(self):
        if not (self.runs and self.frames):
            return None
        try:
            return self.runs.finish(self._snapshot(), self.cloud(), self.view())
        except Exception as e:
            print(f"[runs] could not save: {type(e).__name__}: {e}")
            return None

    def reset(self):
        """Start fresh. The run that just ended is saved; returns its id."""
        with self.lock:
            saved = self._save()
            self.generation = getattr(self, "generation", 0) + 1
            self.map, self.memory = SpaceMap(), ObjectMemory(self.clock)
            self.nav, self.policy = Navigator(self.clock), SpeechPolicy(self.clock)
            self.odo = self.K = self.start = self.frame = None
            self.tracked, self.moving, self.frames, self.vlm_calls = False, False, 0, 0
            self.last_frame = 0.0
            self.outbox, self.said, self.log, self.trail = [], [], [], []
            self.dets, self.facts, self.hazard = [], "", None
            self._floor_tries, self._prev, self._pose_hist, self._hazard_hist = 0, None, [], []
            self._logged = 0.0
            return saved

    # ---------------------------------------------------------------- speech
    def _say(self, kind, text, interrupt=False):
        if not text:
            return
        if interrupt:       # nothing older may play after an alert, except answers
            self.outbox = [m for m in self.outbox if m["kind"] == "answer"]
        self.outbox.append(dict(kind=kind, text=text, interrupt=interrupt))
        self.log = ([dict(kind=kind, text=text, t=self.clock())] + self.log)[:100]
        self.note("say", kind=kind, text=text)

    def drain(self):
        with self.lock:
            out, self.outbox = self.outbox, []
            return out

    def _vlm(self, frame, question=""):
        """Ask the VLM on a thread so the safety loop never waits for it."""
        gen, epoch, facts = self.generation, self.policy.epoch, self.facts
        handled, recent = self.policy.handled(), self.said[-4:]
        chat = [f"{'They' if m['kind'] == 'you' else 'You'}: {m['text']}" for m in self.log
                if m["kind"] in ("you", "answer", "scene") and self.clock() - m["t"] < 120][:6][::-1]
        chat = chat[:-1]            # the last one is this question
        self.vlm_calls += 1

        def work():
            t = time.time()
            if question:
                text, found = self.ask_vlm(frame, facts, question, chat), {}
            else:
                found = self.look(frame, facts, handled, recent)
                text = found["say"]
            with self.lock:
                if gen != self.generation:
                    return
                self.note("vlm", question=question, ms=round((time.time() - t) * 1000), reply=text, **{k: found[k] for k in ("kind", "why") if k in found})
                if not question:
                    text = self.policy.scene_reply(text, epoch, found["kind"])
                    if text:
                        self.said.append(text)
                self._say("answer" if question else "scene", text)
        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------------- frames
    def on_frame(self, bgr):
        t = time.time()
        with self.lock:
            now = self.clock()
            if self.frames and now - self.last_frame > config.IDLE_RESET_S:
                self.reset()
            if self.K is not None and self.frame.shape != bgr.shape:
                self.reset()
                self._say("answer", "The screen turned, so I'm learning the space again.")
            self.last_frame, self.frame = now, bgr
            self.frames += 1
            if self.K is None:
                self.K = intrinsics(bgr.shape[1], bgr.shape[0])
            dets, depth = self.perceive(bgr)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            depth = self._track(gray, depth, dets)
            T = self._pose()
            pts, v, u = backproject(depth, self.K)
            world = apply(T, pts)
            self._moving(gray)
            self._remember(dets, depth, bgr)
            self.hazard = self._find_hazard(dets, pts, world, v, u)
            self._speak(bgr)
            if now - self._logged >= 1:
                self._logged = now
                self.note("frame", n=self.frames, ms=round((time.time() - t) * 1000), size=bgr.shape[1::-1],
                          tracked=self.tracked, moving=bool(self.moving), seen=self.facts,
                          hazard=self.hazard and f"{self.hazard.label} {self.hazard.dist:.1f} m",
                          things=len(self.memory.known()), voxels=len(self.map.voxels), nav=self.nav.name)

    def _pose(self):
        if self.odo is not None:
            return self.odo.T
        T = np.eye(4)
        T[1, 3] = self.map.floor_y - config.CAMERA_HEIGHT_M
        return T

    def _track(self, gray, depth, dets):
        if self.odo is None:
            floor = fit_floor(depth, self.K)
            self._floor_tries += 1
            if floor is None and self._floor_tries < 25:
                return depth
            T0 = np.eye(4)
            if floor is not None:
                T0[:3, :3], self.map.floor_y = align_to_gravity(floor[0]), floor[1]
            self.odo = Odometry(self.K, T0)
        else:
            # The floor is a ruler: without it, scale drifts as the user turns
            # and open floor ends up in the map as a raised obstacle.
            floor = fit_floor(depth, self.K)
            fix = (self.map.floor_y - self.odo.T[1, 3]) / floor[1] if floor else 0
            floor = floor if 0.75 < fix < 1.33 else None    # else it is a table, not the floor
            depth = depth * fix if floor else depth
        # Features on people move with them, which would drag the camera pose.
        d = depth.copy()
        for x in dets:
            if x.label in MOVING:
                d[x.mask] = 0
        self.tracked, scale = self.odo.update(gray, d, metric=floor is not None)
        if self.start is None and self.tracked:
            self.start = self.odo.T[:3, 3].copy()
        return depth * scale

    def _moving(self, gray):
        """Is the wearer walking? Alerts about things they sit beside are noise."""
        now, small = self.clock(), cv2.resize(gray, (80, 60)).astype(np.int16)
        diff = 0 if self._prev is None else float(np.abs(small - self._prev).mean())
        self._prev = small
        if self.tracked:
            self._pose_hist = [(t, p) for t, p in self._pose_hist if now - t < 1.5]
            self._pose_hist.append((now, self.odo.T[:3, 3].copy()))
            t0, p0 = self._pose_hist[0]
            self.moving = now - t0 > 0.3 and np.linalg.norm(self.odo.T[:3, 3] - p0) / (now - t0) > 0.15
        else:
            self._pose_hist = []
            self.moving = diff > 9

    def _remember(self, dets, depth, bgr):
        T = self._pose()
        for d in dets:
            core = cv2.erode(d.mask.astype(np.uint8), np.ones((5, 5))) > 0
            ys, xs = np.nonzero(core if core.sum() > 40 else d.mask)
            z = float(np.median(depth[ys, xs]))
            c = [(np.median(xs) - self.K[0, 2]) * z / self.K[0, 0],
                 (np.median(ys) - self.K[1, 2]) * z / self.K[1, 1], z]
            d.dist, d.pos = z, apply(T, np.array([c]))[0]
        self.dets = dets
        self.facts = ", ".join(f"{d.label} {d.dist:.1f} m {side(bearing(T, d.pos))}" for d in dets[:8])
        if not self.tracked:
            return
        self.memory.observe([d for d in dets if d.label not in MOVING and d.dist < 5], bgr)
        still = np.ones(bgr.shape[:2], bool)
        for d in dets:
            if d.label in MOVING:
                still &= ~d.mask
        still &= clean_edges(depth)
        pts, v, u = backproject(depth, self.K, 2)
        keep = (pts[:, 2] > 0.25) & (pts[:, 2] < 4.5) & still[v, u]
        self.map.add(apply(T, pts[keep]), bgr[v[keep], u[keep]])
        p = self.odo.T[[0, 2], 3].round(2).tolist()
        if not self.trail or np.hypot(p[0] - self.trail[-1][0], p[1] - self.trail[-1][1]) > 0.1:
            self.trail.append(p)

    def _find_hazard(self, dets, pts, world, v, u):
        """Nearest thing in the body-wide corridor ahead, recognised or not."""
        T = self._pose()
        a = yaw(T)
        rel = world - T[:3, 3]
        fwd = rel[:, 0] * np.sin(a) + rel[:, 2] * np.cos(a)
        lat = rel[:, 0] * np.cos(a) - rel[:, 2] * np.sin(a)
        h = self.map.floor_y - world[:, 1]
        hit = (fwd > 0.3) & (fwd < config.OBSTACLE_M) & (np.abs(lat) < config.CORRIDOR_HALF_M) \
            & (h > 0.2) & (h < 2.0)
        if hit.sum() < 60:
            self._hazard_hist = []
            return None
        dist = float(np.percentile(fwd[hit], 10))
        self._hazard_hist = (self._hazard_hist + [(self.clock(), dist)])[-5:]
        if len(self._hazard_hist) < 2:              # one frame can be a depth glitch
            return None
        (t0, d0), t1 = self._hazard_hist[0], self._hazard_hist[-1][0]
        closing = (d0 - dist) / max(t1 - t0, 0.1) > 0.25
        if not (self.moving or closing):
            return None
        front = hit & (fwd < dist + 0.3)
        label, best = "obstacle", 0.35 * front.sum()
        for d in dets:
            n = int((front & d.mask[v, u]).sum())
            if n > best:
                label, best = d.label, n
        ang = float(np.degrees(np.arctan2(np.median(lat[front]), dist)))
        return Hazard(label, dist, ang, bool(np.percentile(h[front], 10) > 1.2), self._way_out(T, a, dist))

    def _way_out(self, T, a, dist):
        """'left' or 'right' if the map shows open floor beside the obstacle, else ''."""
        best, side_ = 0.5, ""
        for name, off in (("left", -0.7), ("right", 0.7)):
            f, l = np.meshgrid(np.arange(0.2, dist + 0.5, CELL), off + np.arange(-0.3, 0.31, CELL))
            xs = T[0, 3] + f * np.sin(a) + l * np.cos(a)
            zs = T[2, 3] + f * np.cos(a) - l * np.sin(a)
            v = np.array([self.map.grid.get((int(i), int(j)), 0)
                          for i, j in zip(np.floor(xs / CELL).flat, np.floor(zs / CELL).flat)])
            if (v >= 1).sum() < 2 and (v < 0).mean() > best:     # seen floor, not just unseen space
                best, side_ = (v < 0).mean(), name
        return side_

    def _speak(self, bgr):
        warning = self.policy.alert(self.hazard)
        self._say("alert", warning, interrupt=True)
        if self.nav.active and not warning:     # keep guiding past a known obstacle
            self._say("nav", self.nav.update(self._pose(), self.tracked, self.map))
        if self.policy.scene_due(self.hazard, self.nav.active):
            self._vlm(bgr.copy())

    # -------------------------------------------------------------- requests
    def on_question(self, text):
        with self.lock:
            self.policy.question_asked()
            self.log = ([dict(kind="you", text=text, t=self.clock())] + self.log)[:100]
            self.note("question", text=text)
            name, x = brain.intent(text)
            reply = getattr(self, f"_do_{name}")(x) if name else None
            if reply:
                self._say("answer", reply)
            elif self.frame is None:
                self._say("answer", "I can't see yet. Please start the camera.")
            else:
                self._vlm(self.frame.copy(), text)

    def _where(self, t):
        T = self._pose()
        n = steps(flat_distance(T, t.pos), config.STEP_M)
        return f"about {n} away, {side(bearing(T, t.pos))}"

    def _do_stop(self, _):
        if not self.nav.active:
            return "Okay."
        self.nav.stop()
        return "Navigation stopped."

    def _do_back(self, _):
        if self.start is None:
            return "I have not mapped where you started yet."
        self.nav.start("starting point", self.start)
        return "Okay, taking you back to where you started."

    def _do_remember(self, x):
        if not self.tracked:
            return "I'm not sure where we are yet. Look around slowly, then try again."
        self.memory.add_place(x, self.odo.T[:3, 3].copy())
        return f"Okay, I'll remember this spot as {x}."

    def _do_go(self, x):
        t = self.memory.find(x)
        if t is None:
            return f"I haven't seen {x} yet. Look around slowly and ask me again."
        self.nav.start(x, t.pos)
        return f"Okay, guiding you to the {x}, {self._where(t)}."

    def _do_where(self, x):
        t = self.memory.find(x)
        if t is None:
            return None         # not in memory: let the VLM look at the current view
        if t.place:
            return f"The {x} is {self._where(t)}."
        moved = " It has been moved since I first saw it." if t.moved else ""
        return f"I saw your {x} {ago(self.clock() - t.last)}, {self._where(t)}.{moved}"

    def _do_list(self, _):
        T = self._pose()
        near = sorted(self.memory.known(), key=lambda t: flat_distance(T, t.pos))[:5]
        if not near:
            return None
        return "Around you: " + "; ".join(f"{t.label}, {self._where(t)}" for t in near) + "."

    # ------------------------------------------------------------- dashboard
    def state(self):
        with self.lock:
            if self.frames and self.clock() - self.last_frame > config.IDLE_RESET_S:
                self.reset()
            return self._snapshot()

    def _snapshot(self):
        with self.lock:
            now, T = self.clock(), self._pose()
            live = self.frames > 0 and now - self.last_frame < 3
            return dict(
                live=live, generation=self.generation, voxel=VOXEL, tracked=self.tracked, moving=bool(self.moving), frames=self.frames,
                vlm_calls=self.vlm_calls, vlm_ready=bool(config.VLM_KEY),
                next_scene=max(0, round(config.SCENE_EVERY_S - (now - self.policy.last_scene))),
                hazard=self.hazard and dict(label=self.hazard.label, dist=round(self.hazard.dist, 2)),
                nav=dict(name=self.nav.name, path=[list(map(int, c)) for c in self.nav.path])
                if self.nav.active else None,
                pose=[float(T[0, 3]), float(self.map.floor_y - T[1, 3]), float(T[2, 3]), yaw(T)],
                trail=self.trail[-400:], log=self.log,
                things=[dict(id=t.id, label=t.label, place=t.place, moved=t.moved, thumb=t.thumb,
                             ago=ago(now - t.last), pos=[round(float(t.pos[0]), 2),
                                                         round(float(self.map.floor_y - t.pos[1]), 2),
                                                         round(float(t.pos[2]), 2)])
                        for t in self.memory.known()])

    def cloud(self, since=0):
        """Voxels found after the first `since`, as int32 rows: x, height, z, rgb."""
        with self.lock:
            fy, new = int(round(self.map.floor_y / VOXEL)), self.map.voxels[since:]
        a = np.array(new, np.int32).reshape(-1, 4)
        a[:, 1] = fy - a[:, 1]
        return a.tobytes()

    def view(self):
        """Latest frame with detections drawn, as JPEG bytes."""
        with self.lock:
            if self.frame is None:
                return None
            img, dets, hz = self.frame.copy(), self.dets, self.hazard
        for d in dets:
            hot = hz is not None and hz.label == d.label
            col = (90, 90, 255) if hot else (190, 220, 90)
            img[d.mask] = (img[d.mask] * 0.7 + np.array(col) * 0.3).astype(np.uint8)
            cv2.rectangle(img, d.box[:2], d.box[2:], col, 2)
            cv2.putText(img, f"{d.label} {d.dist:.1f}m", (d.box[0] + 4, d.box[1] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
