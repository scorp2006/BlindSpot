"""The remembered world: 3D points, a walkability grid, and objects.

Object memory follows the ideas in REMIND (arXiv 2607.09267): appearance
descriptors, global Hungarian assignment, and an explicit "ambiguous" outcome
instead of a confident wrong identity. It is our own much smaller implementation.
"""
import base64
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

VOXEL, CELL = 0.02, 0.10
MOVING = {"person", "dog", "cat", "bird", "car", "bicycle", "motorcycle", "bus", "truck"}


class SpaceMap:
    def __init__(self):
        self.seen = {}      # voxel -> times observed
        self.voxels = []    # confirmed voxels: (x, y, z, rgb), in order of discovery
        self.grid = {}      # (cx,cz) -> evidence; positive blocked, negative floor
        self.floor_y = 1.3

    def add(self, pts, bgr, max_voxels=250000):
        h = self.floor_y - pts[:, 1]
        for mask, step, cap in ((np.abs(h) < 0.10, -1, 8), ((h > 0.18) & (h < 1.9), 1, 8)):
            cells, n = np.unique(np.floor(pts[mask][:, [0, 2]] / CELL).astype(int), axis=0,
                                 return_counts=True)
            for c, k in zip(map(tuple, cells.tolist()), n):
                if k >= 2:
                    self.grid[c] = int(np.clip(self.grid.get(c, 0) + step, -cap, cap))
        if len(self.voxels) < max_voxels:
            q = np.floor(pts / VOXEL).astype(np.int64) + (1 << 20)
            keys, inv, n = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2],
                                     return_inverse=True, return_counts=True)
            col = np.stack([np.bincount(inv, bgr[:, c]) / n for c in (2, 1, 0)], 1).astype(int)
            packed = (col[:, 0] << 16) | (col[:, 1] << 8) | col[:, 2]
            seen, low = self.seen, (1 << 21) - 1
            for k, c in zip(keys.tolist(), packed.tolist()):
                times = seen[k] = seen.get(k, 0) + 1
                if times == 3:      # a depth glitch rarely lands in one spot 3 times
                    self.voxels.append(((k >> 42) - (1 << 20), ((k >> 21) & low) - (1 << 20),
                                        (k & low) - (1 << 20), c))

    def blocked(self):
        return {c for c, v in self.grid.items() if v >= 2}

    def free(self):
        return {c for c, v in self.grid.items() if v < 0}


@dataclass
class Thing:
    id: int
    label: str
    pos: np.ndarray
    emb: np.ndarray
    first: float
    last: float
    seen: int = 1
    moved: bool = False
    thumb: str = ""
    place: bool = False
    hist: list = field(default_factory=list)


def thumbnail(frame, box):
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    s = 96 / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
    return base64.b64encode(cv2.imencode(".jpg", crop)[1]).decode()


class ObjectMemory:
    NEAR_M, SAME_LOOK, STRONG_LOOK, MARGIN = 0.9, 0.35, 0.72, 0.06

    def __init__(self, clock=time.time):
        self.things, self.clock, self._next = [], clock, 1

    def _new(self, label, pos, emb, **kw):
        now = self.clock()
        t = Thing(self._next, label, np.asarray(pos, float), emb, now, now, **kw)
        self._next += 1
        self.things.append(t)
        return t

    def observe(self, dets, frame=None):
        """dets: objects with label, pos (world), emb, box. Returns a Thing, or
        None where identity is ambiguous, for each detection."""
        out = [None] * len(dets)
        pool = [t for t in self.things if not t.place]
        ambiguous = set()
        if dets and pool:
            cost = np.full((len(dets), len(pool)), 9.0)
            for i, d in enumerate(dets):
                far_looks = []
                for j, t in enumerate(pool):
                    if t.label != d.label:
                        continue
                    look, dist = float(d.emb @ t.emb), float(np.linalg.norm(d.pos - t.pos))
                    if dist < self.NEAR_M and look > self.SAME_LOOK:
                        cost[i, j] = (1 - look) + dist / self.NEAR_M * 0.5
                    elif look > self.STRONG_LOOK and self.clock() - t.last > 2:
                        cost[i, j] = 2 + (1 - look)     # same look elsewhere: it moved
                        far_looks.append(look)
                if cost[i].min() >= 2 and len(far_looks) > 1:
                    a, b = sorted(far_looks)[-1:-3:-1]
                    if a - b < self.MARGIN:             # lookalikes: do not guess
                        ambiguous.add(i)
                        cost[i] = 9
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] >= 9:
                    continue
                d, t = dets[i], pool[j]
                moved = bool(cost[i, j] >= 2)     # a numpy bool cannot be saved as JSON
                t.moved = moved or t.moved
                t.pos = d.pos.copy() if moved else 0.8 * t.pos + 0.2 * d.pos
                emb = 0.9 * t.emb + 0.1 * d.emb
                t.emb = emb / (np.linalg.norm(emb) + 1e-9)
                t.seen, t.last = t.seen + 1, self.clock()
                if frame is not None and (t.seen == 3 or t.seen % 25 == 0):
                    t.thumb = thumbnail(frame, d.box)
                out[i] = t
        for i, d in enumerate(dets):
            if out[i] is None and i not in ambiguous:
                out[i] = self._new(d.label, d.pos, d.emb)
        now = self.clock()      # forget one-frame misdetections
        self.things = [t for t in self.things if t.place or t.seen >= 3 or now - t.last < 5]
        return out

    def add_place(self, name, pos):
        self.things = [t for t in self.things if not (t.place and t.label == name)]
        return self._new(name, pos, np.zeros(1), seen=99, place=True)

    def known(self):
        return [t for t in self.things if t.seen >= 3]

    def find(self, name):
        """Most recently seen match for a spoken name, or None."""
        want = {name} | ALIASES.get(name, set())
        hits = [t for t in self.known() if t.label in want]
        return max(hits, key=lambda t: (t.place, t.last)) if hits else None


ALIASES = {
    "phone": {"cell phone"}, "mobile": {"cell phone"}, "bag": {"backpack", "handbag", "suitcase"},
    "sofa": {"couch"}, "table": {"dining table"}, "desk": {"dining table"}, "television": {"tv"},
    "computer": {"laptop"}, "plant": {"potted plant"}, "mug": {"cup"}, "glass": {"cup", "wine glass"},
    "water bottle": {"bottle"}, "fridge": {"refrigerator"}, "seat": {"chair", "couch"},
}


def steps(dist, step_m):
    n = max(1, round(dist / step_m))
    return f"{n} step{'s' if n > 1 else ''}"


def bearing(T, pos):
    """Angle to pos in degrees from where the camera faces; right is positive."""
    d = np.asarray(pos) - T[:3, 3]
    a = math.atan2(d[0], d[2]) - math.atan2(T[0, 2], T[2, 2])
    return math.degrees((a + math.pi) % (2 * math.pi) - math.pi)


def side(deg):
    a = abs(deg)
    if a < 20:
        return "straight ahead"
    if a > 135:
        return "behind you"
    way = "right" if deg > 0 else "left"
    return f"slightly to your {way}" if a < 50 else f"on your {way}"


def flat_distance(T, pos):
    return float(np.hypot(pos[0] - T[0, 3], pos[2] - T[2, 3]))
