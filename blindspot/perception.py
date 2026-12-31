"""Local GPU models: YOLO segmentation, metric depth, DINOv2 appearance."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from blindspot import config


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple
    mask: np.ndarray            # bool, full frame
    emb: np.ndarray = None
    dist: float = 0.0           # metres from the camera
    pos: np.ndarray = None      # world position, filled in by the session


class Perception:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModel, AutoModelForDepthEstimation
        from ultralytics import YOLO
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.yolo = YOLO(config.YOLO_MODEL)
        self.depth_proc = AutoImageProcessor.from_pretrained(config.DEPTH_MODEL)
        self.depth_net = AutoModelForDepthEstimation.from_pretrained(
            config.DEPTH_MODEL, torch_dtype=self.dtype).to(self.dev).eval()
        self.embed_net = AutoModel.from_pretrained(
            config.EMBED_MODEL, torch_dtype=self.dtype).to(self.dev).eval()
        self(np.zeros((480, 640, 3), np.uint8))     # warm up

    @torch.inference_mode()
    def depth(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = self.depth_proc(images=rgb, return_tensors="pt")["pixel_values"]
        d = self.depth_net(x.to(self.dev, self.dtype)).predicted_depth[None].float()
        d = torch.nn.functional.interpolate(d, bgr.shape[:2], mode="bilinear")[0, 0]
        return d.cpu().numpy() * config.DEPTH_SCALE

    @torch.inference_mode()
    def embed(self, bgr, boxes):
        crops = [cv2.cvtColor(cv2.resize(bgr[y1:y2, x1:x2], (224, 224)), cv2.COLOR_BGR2RGB)
                 for x1, y1, x2, y2 in boxes]
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(self.dev, self.dtype) / 255
        mean = x.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
        std = x.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
        e = self.embed_net((x - mean) / std).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(e, dim=1).cpu().numpy()

    def __call__(self, bgr):
        """Returns (detections, depth in metres)."""
        h, w = bgr.shape[:2]
        depth = self.depth(bgr)
        r = self.yolo.predict(bgr, conf=config.YOLO_CONF, retina_masks=True, max_det=12,
                              device=0 if self.dev == "cuda" else "cpu", verbose=False)[0]
        dets = []
        if r.masks is not None:
            for box, cls, conf, m in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls, r.boxes.conf,
                                         r.masks.data.cpu().numpy()):
                x1, y1, x2, y2 = np.clip(box, 0, [w, h, w, h]).astype(int).tolist()
                m = m > 0.5
                if x2 - x1 < 12 or y2 - y1 < 12 or m.sum() < 60:
                    continue
                dets.append(Detection(r.names[int(cls)], float(conf), (x1, y1, x2, y2), m,
                                      dist=float(np.median(depth[m]))))
        if dets:
            for d, e in zip(dets, self.embed(bgr, [d.box for d in dets])):
                d.emb = e
        return dets, depth
