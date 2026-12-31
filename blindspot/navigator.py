"""Route planning over the walkability grid, and spoken turn-by-turn guidance."""
import heapq
import math
import time

import numpy as np

from blindspot import config
from blindspot.world import CELL, bearing, flat_distance, steps

INFLATE = 3             # cells kept clear around obstacles (0.3 m)
COMFORT = 6             # up to here (0.6 m) allowed but avoided: tracking drifts a little
NEAR_COST = 4.0
UNKNOWN_COST = 3.0      # prefer floor we have actually seen
MAX_EXPAND = 30000


def cell(p):
    return int(math.floor(p[0] / CELL)), int(math.floor(p[2] / CELL))


def plan(start, goal, blocked, free, clearance=INFLATE):
    """A* from start to goal (world points). List of cells, or None."""
    s, g = cell(start), cell(goal)
    def grow(cells, n):
        disc = [(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1) if i * i + j * j <= n * n]
        return {(x + i, z + j) for x, z in cells for i, j in disc}

    # The target object is itself an obstacle, and the user may stand near one.
    core = {c for c in blocked if math.dist(c, g) > 6 and math.dist(c, s) > 2}
    walls, near = grow(core, clearance), grow(core, COMFORT)
    walls -= {c for c in walls - core if math.dist(c, s) <= 4}
    walls.discard(s)

    def h(c):
        dx, dz = abs(c[0] - g[0]), abs(c[1] - g[1])
        return max(dx, dz) + 0.414 * min(dx, dz)

    heap, cost, came, done = [(h(s), s)], {s: 0.0}, {}, set()
    while heap and len(done) < MAX_EXPAND:
        _, c = heapq.heappop(heap)
        if c in done:
            continue
        done.add(c)
        if c == g:
            path = [c]
            while c in came:
                c = came[c]
                path.append(c)
            return path[::-1]
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                n = (c[0] + i, c[1] + j)
                if (i or j) and n not in walls and n not in done:
                    new = cost[c] + math.hypot(i, j) * (
                        (1.0 if n in free else UNKNOWN_COST) + (NEAR_COST if n in near else 0))
                    if new < cost.get(n, 1e18):
                        cost[n], came[n] = new, c
                        heapq.heappush(heap, (new + h(n), n))
    return None


class Navigator:
    ARRIVE_M, REPLAN_S, REPEAT_S, MIN_GAP_S = 0.9, 1.0, 7.0, 2.5

    def __init__(self, clock=time.time):
        self.clock = clock
        self.stop()

    def stop(self):
        self.target, self.name, self.path = None, "", []
        self._planned = self._spoke = -1e9
        self._last, self._lost_since = "", None

    @property
    def active(self):
        return self.target is not None

    def start(self, name, pos):
        self.stop()
        self.target, self.name = np.asarray(pos, float), name

    def _say(self, key, text):
        now = self.clock()
        gap = self.REPEAT_S if key == self._last else self.MIN_GAP_S
        if key == "fwd" and self._last not in ("", "fwd"):
            gap = 0         # facing the right way: say so at once or they over-turn
        if now - self._spoke < gap:
            return None
        self._last, self._spoke = key, now
        return text

    def update(self, T, tracked, space):
        """Next instruction to speak, or None."""
        if not self.active:
            return None
        now = self.clock()
        if not tracked:
            self._lost_since = self._lost_since or now
            if now - self._lost_since > 2:
                return self._say("lost", "Please stop. I lost track of where we are. "
                                         "Turn slowly back the way you came.")
            return None
        self._lost_since = None
        if flat_distance(T, self.target) < self.ARRIVE_M:
            where, name = bearing(T, self.target), self.name
            self.stop()
            way = "in front of you" if abs(where) < 35 else f"on your {'right' if where > 0 else 'left'}"
            return f"You have arrived. The {name} is {way}."
        if now - self._planned >= self.REPLAN_S:
            self._planned = now
            at = T[:3, 3], self.target, space.blocked(), space.free()
            # Noisy depth narrows real gaps, so try a tighter fit before giving up.
            self.path = plan(*at) or plan(*at, clearance=INFLATE - 1) or []
        if not self.path:
            return self._say("none", "I can't see a clear way yet. Please stop and look around slowly.")
        here = np.array([T[0, 3], 0, T[2, 3]])
        pts = [np.array([(c[0] + .5) * CELL, 0, (c[1] + .5) * CELL]) for c in self.path]
        i = min(range(len(pts)), key=lambda k: np.linalg.norm(pts[k] - here))
        ahead = next((k for k in range(i, len(pts)) if np.linalg.norm(pts[k] - here) > 1.0), len(pts) - 1)
        turn = bearing(T, pts[ahead])
        if abs(turn) < 22:
            far = ahead
            while far + 1 < len(pts) and abs(bearing(T, pts[far + 1])) < 22:
                far += 1
            n = steps(np.linalg.norm(pts[far] - here), config.STEP_M)
            return self._say("fwd", f"Walk forward {n}.")
        way = "right" if turn > 0 else "left"
        if abs(turn) < 55:
            return self._say(f"slight {way}", f"Turn slightly {way}.")
        if abs(turn) < 135:
            return self._say(way, f"Turn {way}.")
        return self._say("around", f"Turn around, to your {way}.")
