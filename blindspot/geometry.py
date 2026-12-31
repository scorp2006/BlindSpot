"""Camera geometry and visual odometry.

Frames: camera and world are both x right, y DOWN, z forward (right-handed). The
world origin is the first camera position and world y is aligned with gravity
using the floor plane, so height above floor = floor_y - y.
"""
import math

import cv2
import numpy as np

from blindspot import config


def intrinsics(w, h):
    f = max(w, h) / 2 / math.tan(math.radians(config.LONG_SIDE_FOV_DEG) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def backproject(depth, K, stride=4):
    """Depth image -> (N,3) camera points plus their (v,u) pixels."""
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    v, u = v.ravel(), u.ravel()
    z = depth[v, u]
    pts = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return pts, v, u


def clean_edges(depth, limit=0.06):
    """Mask of pixels away from depth jumps, where depth smears between objects."""
    k = np.ones((5, 5), np.uint8)
    d = depth.astype(np.float32)
    return (cv2.dilate(d, k) - cv2.erode(d, k)) < limit * d


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def fit_floor(depth, K, rng=None):
    """RANSAC the floor in the lower half. Returns (down_unit, distance) or None."""
    rng = rng or np.random.default_rng(0)
    pts, v, _ = backproject(depth, K, 8)
    pts = pts[(v > depth.shape[0] * 0.5) & (pts[:, 2] > 0.3) & (pts[:, 2] < 6)]
    if len(pts) < 100:
        return None
    best, best_n = None, 0
    for _ in range(120):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        n = n if n[1] > 0 else -n
        d = float(n @ a)
        if n[1] < math.cos(math.radians(50)) or not 0.6 < d < 2.2:
            continue
        inliers = np.abs(pts @ n - d) < 0.04 + 0.01 * pts[:, 2]
        if inliers.sum() > best_n:
            best_n, best = int(inliers.sum()), inliers
    if best is None or best_n < 0.3 * len(pts):
        return None
    p = pts[best]
    n = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][2]
    n = n if n[1] > 0 else -n
    return n, float(n @ p.mean(0))


def align_to_gravity(down):
    """Rotation taking the camera-frame 'down' vector to world +y."""
    y = np.array([0.0, 1, 0])
    axis = np.cross(down, y)
    s, c = np.linalg.norm(axis), float(down @ y)
    return np.eye(3) if s < 1e-6 else cv2.Rodrigues(axis / s * math.atan2(s, c))[0]


def yaw(T):
    """Heading in radians; positive is to the right."""
    return math.atan2(T[0, 2], T[2, 2])


class Odometry:
    """Keyframe tracking: ORB matches + PnP against 3D points from earlier depth.

    Old keyframes are kept, so a lost camera recovers when it sees a known place.
    ponytail: no bundle adjustment or loop closure, so long walks drift; swap in
    Map2SLAM/LingBot-Map or ARKit poses if room-scale accuracy is not enough.
    """
    MIN_INLIERS, LOST_LIMIT, MAX_KF = 15, 12, 60

    def __init__(self, K, T0=None):
        self.K = K
        self.T = np.eye(4) if T0 is None else T0.copy()
        self.orb = cv2.ORB_create(1200, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keyframes, self.ref, self.lost, self.reanchors = [], None, 0, 0

    def _add_keyframe(self, kps, desc, depth):
        if desc is None or len(kps) < 30:
            return
        uv = np.array([k.pt for k in kps])
        z = depth[uv[:, 1].astype(int), uv[:, 0].astype(int)]
        ok = (z > 0.3) & (z < 6)
        if ok.sum() < 30:
            return
        uv, z = uv[ok], z[ok]
        cam = np.stack([(uv[:, 0] - self.K[0, 2]) * z / self.K[0, 0],
                        (uv[:, 1] - self.K[1, 2]) * z / self.K[1, 1], z], 1)
        self.ref = dict(desc=desc[ok], pts=apply(self.T, cam), T=self.T.copy())
        self.keyframes.append(self.ref)
        if len(self.keyframes) > self.MAX_KF:
            self.keyframes.pop(1)

    def _pnp(self, kf, kps, desc, need):
        pairs = self.matcher.knnMatch(desc, kf["desc"], k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < need:
            return None
        obj = kf["pts"][[m.trainIdx for m in good]]
        img = np.array([kps[m.queryIdx].pt for m in good])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.K, None, iterationsCount=150,
                                                 reprojectionError=4.0, confidence=0.995)
        if not ok or inl is None or len(inl) < max(need, 0.35 * len(good)):
            return None
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rvec, tvec)
        Tcw = np.eye(4)
        Tcw[:3, :3], Tcw[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        return np.linalg.inv(Tcw), obj[inl], img[inl]

    def update(self, gray, depth, metric=False):
        """Returns (tracked, scale). Multiply this frame's depth by scale to
        keep it consistent with the map. metric: depth is already true to scale."""
        kps, desc = self.orb.detectAndCompute(gray, None)
        if self.ref is None:
            self._add_keyframe(kps, desc, depth)
            return self.ref is not None, 1.0
        found = None
        if desc is not None and len(kps) >= self.MIN_INLIERS:
            found = self._pnp(self.ref, kps, desc, self.MIN_INLIERS)
            if found is not None:
                # Reject teleports: nobody walks 0.8 m between frames.
                jump = np.linalg.norm(found[0][:3, 3] - self.T[:3, 3])
                if jump > 0.8 + 0.3 * self.lost:
                    found = None
            if found is None:
                for kf in self.keyframes[::-1][:20]:
                    if kf is not self.ref:
                        found = self._pnp(kf, kps, desc, 30)
                        if found is not None:
                            self.ref = kf
                            break
        if found is None:
            self.lost += 1
            if self.lost > self.LOST_LIMIT:     # start again from the last known pose
                self.lost, self.reanchors = 0, self.reanchors + 1
                self._add_keyframe(kps, desc, depth)
            return False, 1.0
        self.lost = 0
        self.T, obj, img = found
        z_true = apply(np.linalg.inv(self.T), obj)[:, 2]
        z_pred = depth[img[:, 1].astype(int), img[:, 0].astype(int)]
        ok = z_pred > 0.1
        scale = float(np.clip(np.median(z_true[ok] / z_pred[ok]), 0.6, 1.6)) if ok.sum() > 8 and not metric else 1.0
        rel = np.linalg.inv(self.ref["T"]) @ self.T
        turned = math.acos(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1))
        if len(obj) < 60 or np.linalg.norm(rel[:3, 3]) > 0.4 or turned > math.radians(18):
            self._add_keyframe(kps, desc, depth * scale)
        return True, scale
