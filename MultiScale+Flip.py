#!/usr/bin/env python3
"""
yolc_infer.py - YOLC-style "You Only Look Clusters" inference for Ultralytics YOLO26.

Port of the inference idea from https://github.com/dawn-ech/YOLC (Liu et al., IEEE T-ITS 2024)
to an NMS-free YOLO26 detector, with fixes for the weak spots of the original pipeline.

Pipeline (per image)
  1. Global pass       : YOLO26 on the full image (coarse detections).
  2. Density map (LSM) : YOLC thresholds a CenterNet heatmap and counts hot pixels in a 16x10 grid.
                         YOLO26 has no heatmap, so we splat the coarse detections themselves into the
                         grid, weighted toward TINY objects (zooming helps those, not big buses).
  3. Clusters          : adaptive cell selection (YOLC used a fixed top-15) -> 8-connected components
                         -> rank by tiny-object mass (YOLC ranked by area) -> keep top-k.
  4. Windows           : expand 1.2x (as YOLC). Every window is run at a fixed ZOOM relative to the
                         global pass. Clusters too large for that zoom are split into overlapping
                         tiles (YOLC just upscaled big crops 1.5x, which blows up memory or loses zoom).
  5. Refine            : YOLO26 on each crop.
  6. Fusion "yolc+"    : YOLC rule (crop results replace global results inside the crop), optionally
                         size-aware (--keep-large: big objects keep their global box), plus
                         truncation handling: crop boxes touching an inner crop edge are dropped and
                         global boxes crossing that edge are kept. A cross-source NMS then removes
                         duplicates between overlapping crops and the global pass. Two boxes from the
                         same pass are never suppressed by it, so dense crowds stay intact.

Matching `yolo val`
  The global pass reproduces Ultralytics val exactly: val-style letterbox (extra half-stride pad),
  NMS IoU 0.7, and multi-label NMS during --eval. Plain predict() defaults (iou=0.5, single-label,
  minimal padding) cost ~0.03 mAP50-95 on VisDrone.

Multi-scale (optional, YOLC's "*" setting)
  --scales 1,1.25,1.5 --flip runs the global pass at several input sizes plus horizontal flips and merges
  them with weighted box fusion; the density map is then built from the merged result. --ms-crops applies
  the same to the crops.

Modes
  * predict (default) : run on images / folders / video / a dataset split, save visualisations + labels
  * --eval            : run on a split that has YOLO labels and report P/R/mAP50/mAP50-95 for the
                        plain global pass vs. cluster inference (optionally uniform tiling and a
                        parameter sweep). The global pass is shared across all variants.

Examples (Windows PowerShell)
  python yolc_infer.py --eval
  python yolc_infer.py --eval --eval-tiles --sweep "zoom=1.5,2,2.5;top_k=2,3,4"
  python yolc_infer.py --eval --zoom 1.5 --top-k 3 --coco-eval VisDrone2019-DET_val_coco.json
  python yolc_infer.py --eval --scales 1,1.25,1.5 --flip --coco-eval VisDrone2019-DET_val_coco.json
  python yolc_infer.py --source C:/dino/VisDrone_YOLO/images/test --save-vis --save-txt
  python yolc_infer.py --source drone.mp4 --save-vis
"""
from __future__ import annotations

import argparse
import copy
import glob
import itertools
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

# ----------------------------------------------------------------------------------------------
# Defaults for the user's setup (override on the command line)
# ----------------------------------------------------------------------------------------------
DEFAULT_WEIGHTS = r"C:\dino\runs\detect\y26l_dinokd\weights\best.pt"
DEFAULT_DATA = r"C:\dino\VisDrone_YOLO\visdrone.yaml"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}


# ----------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------
@dataclass
class ClusterCfg:
    # global pass
    imgsz: int = 0                 # 0 -> use the imgsz the model was trained with
    conf: float = 0.25             # output confidence threshold (eval forces 0.001)
    max_det: int = 1000            # VisDrone has >300 objects in some frames; 300 caps recall
    # density map (LSM replacement)
    density_conf: float = 0.05     # coarse detections above this build the density map (low conf in
                                   # crowded tiny regions is exactly the signal we want)
    tiny_ref: float = 32.0         # px; objects <= this weigh 1.0, larger ones weigh tiny_ref/size
    grid_long: int = 16            # cells along the long image side (YOLC: 16x10)
    cell_rel: float = 0.25         # a cell is "hot" if mass >= cell_rel * max cell mass ...
    cell_min: float = 1.0          # ... and >= this absolute mass (~1 tiny object)
    top_cells: int = 24            # cap on hot cells (YOLC used exactly 15)
    # clusters / windows
    top_k: int = 3                 # clusters kept per image (YOLC k=2)
    min_cluster_mass: float = 2.0  # ignore clusters with fewer than ~2 tiny objects
    expand: float = 1.2            # YOLC box_scale_ratio
    zoom: float = 1.5              # crop resolution relative to the global pass (best on VisDrone)
    max_native_scale: float = 2.0  # never upsample crops beyond 2x native pixels
    crop_imgsz: int = 0            # 0 -> same as global imgsz (max network input for a crop)
    min_crop_frac: float = 0.5     # small clusters grow to >= this fraction of the max crop size
    tile_overlap: float = 0.2      # overlap between tiles when a cluster is split
    max_crops: int = 6             # hard cap on crop passes per image
    # fusion
    fuse: str = "yolc+"            # yolc+ | yolc | nms
    fuse_iou: float = 0.6          # YOLC test_cfg nms iou_threshold
    edge_net: float = 4.0          # px at crop network resolution for "touches the crop edge"
    # multi-scale / flip test-time augmentation (YOLC's "*" rows: scales 1.0/1.25/1.5)
    scales: str = "1"              # relative to imgsz, e.g. "1,1.25,1.5" ("/" also works: handy in --sweep)
    flip: bool = False             # add a horizontally flipped pass per scale
    ms_crops: bool = False         # also apply scales/flip to the crop passes (slower)
    ms_merge: str = "wbf"          # wbf (weighted box fusion) | nms
    ms_iou: float = 0.6            # IoU for merging the multi-scale passes
    keep_large: float = 48.0       # size-aware fusion (yolc+ only). Objects at least this many px (sqrt area,
                                   # as seen by the GLOBAL pass at imgsz) keep their global box: crops then
                                   # only contribute small/medium objects. 0 = off (pure YOLC replacement).

    def resolved(self, train_imgsz: int) -> "ClusterCfg":
        c = copy.copy(self)
        if not c.imgsz:
            c.imgsz = train_imgsz
        if not c.crop_imgsz:
            c.crop_imgsz = c.imgsz
        return c


@dataclass
class Dets:
    xyxy: np.ndarray   # (N,4) float32, original-image pixels
    conf: np.ndarray   # (N,) float32
    cls: np.ndarray    # (N,) int64

    @staticmethod
    def empty() -> "Dets":
        return Dets(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))

    def __len__(self):
        return len(self.conf)

    def select(self, m) -> "Dets":
        return Dets(self.xyxy[m], self.conf[m], self.cls[m])

    @staticmethod
    def cat(items: list["Dets"]) -> "Dets":
        items = [d for d in items if len(d)]
        if not items:
            return Dets.empty()
        return Dets(np.concatenate([d.xyxy for d in items]), np.concatenate([d.conf for d in items]),
                    np.concatenate([d.cls for d in items]))


@dataclass
class Window:
    x1: float
    y1: float
    x2: float
    y2: float
    mass: float = 0.0
    scale: float = 1.0   # network px per native px used for this crop
    imgsz: int = 640
    cx: float | None = None  # density-weighted centroid (clusters only)
    cy: float | None = None

    @property
    def area(self):
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class FrameResult:
    dets: Dets
    windows: list[Window] = field(default_factory=list)
    grid: np.ndarray | None = None
    n_passes: int = 1


# ----------------------------------------------------------------------------------------------
# Detector wrapper (Ultralytics YOLO26)
# ----------------------------------------------------------------------------------------------
class Detector:
    def __init__(self, weights: str, device: str | None, half: bool, max_det: int, iou: float = 0.7,
                 end2end: bool = False, multi_label: bool = False):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.names = self.model.names
        if device is None:
            device = "0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.half = bool(half) and str(device) != "cpu" and torch.cuda.is_available()
        self.max_det = max_det
        self.train_imgsz = self._train_imgsz()
        self._set_head_max_det()
        # Ultralytics >= late 8.4 replaced `half` with `quantize` (and warns on every call if `half` is passed)
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
            new_api = "quantize" in DEFAULT_CFG_DICT
        except Exception:
            new_api = False
        if new_api:
            self.prec_kw = {"quantize": 16} if self.half else {}
        else:
            self.prec_kw = {"half": self.half}
        # NMS: Ultralytics 8.4.x runs YOLO26 with its one-to-many head + NMS by default (nms=None), and
        # predict() defaults to iou=0.5 while val() uses 0.7. 0.5 suppresses neighbours in dense crowds,
        # which cost ~0.03 mAP50-95 on VisDrone, so the IoU is set explicitly (default 0.7 = val).
        # end2end=True switches to the NMS-free one-to-one head (nms=False) where supported.
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT as _D
            has_nms_arg = "nms" in _D
        except Exception:
            has_nms_arg = False
        self.nms_kw = {"iou": iou}
        if has_nms_arg:
            self.nms_kw["nms"] = False if end2end else None
        # Ultralytics val() runs NMS with multi_label=True (a box is kept once per class above conf);
        # predict() keeps only the best class. Benchmarks (and YOLC's CenterNet top-k) score the multi-label
        # way, so evaluation turns this on to match `yolo val`; deployment output should leave it off.
        self.multi_label = multi_label and not end2end

    def _train_imgsz(self) -> int:
        sources = [((getattr(self.model, "ckpt", None) or {}).get("train_args") or {}),
                   getattr(self.model, "overrides", {}) or {}]
        for s in sources:
            v = s.get("imgsz") if isinstance(s, dict) else None
            if v:
                return int(max(v) if isinstance(v, (list, tuple)) else v)
        return 640

    def _set_head_max_det(self):
        # YOLO26 is end-to-end: the head itself keeps only top-`max_det` queries (default 300).
        # Recent Ultralytics versions propagate predict(max_det=...) to the head; older ones don't.
        try:
            for m in self.model.model.modules():
                if hasattr(m, "max_det") and isinstance(getattr(m, "max_det"), int):
                    m.max_det = max(self.max_det, 300)
        except Exception:
            pass

    def __call__(self, img_bgr: np.ndarray, imgsz: int, conf: float) -> Dets:
        if self.multi_label:
            import ultralytics.utils.nms as _nms
            orig = _nms.non_max_suppression

            def _ml(*a, **k):
                k["multi_label"] = True
                return orig(*a, **k)

            _nms.non_max_suppression = _ml
            try:
                return self._predict(img_bgr, imgsz, conf)
            finally:
                _nms.non_max_suppression = orig
        return self._predict(img_bgr, imgsz, conf)

    def _predict(self, img_bgr: np.ndarray, imgsz: int, conf: float) -> Dets:
        # Letterbox exactly like `yolo val` (rect, batch=1): long side -> imgsz (ceil rounding, INTER_LINEAR),
        # then pad to ceil(shape/32 + 0.5)*32, i.e. an extra half stride. Ultralytics predict() pads minimally;
        # that alone cost ~0.01 mAP50-95 vs val. Predict's own letterbox then becomes a no-op.
        h0, w0 = img_bgr.shape[:2]
        r = imgsz / max(h0, w0)
        w, h = min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)
        im = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR) if (w, h) != (w0, h0) else img_bgr
        s_ = np.array([h, w], np.float64) / max(h, w)
        H, W = (np.ceil(s_ * imgsz / 32 + 0.5).astype(int) * 32).tolist()
        top, left = (H - h) // 2, (W - w) // 2
        canvas = np.full((H, W, 3), 114, np.uint8)
        canvas[top:top + h, left:left + w] = im
        d = self._predict_raw(canvas, max(H, W), conf)
        if len(d):
            d.xyxy[:, [0, 2]] = ((d.xyxy[:, [0, 2]] - left) * (w0 / w)).clip(0, w0)
            d.xyxy[:, [1, 3]] = ((d.xyxy[:, [1, 3]] - top) * (h0 / h)).clip(0, h0)
        return d

    def _predict_raw(self, img_bgr: np.ndarray, imgsz: int, conf: float) -> Dets:
        r = self.model.predict(img_bgr, imgsz=int(imgsz), conf=conf, max_det=self.max_det,
                               device=self.device, verbose=False, **self.prec_kw, **self.nms_kw)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return Dets.empty()
        return Dets(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                    b.cls.cpu().numpy().astype(np.int64))


# ----------------------------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix (len(a), len(b)) for xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def ceil32(x: float) -> int:
    return int(math.ceil(x / 32.0) * 32)


# ----------------------------------------------------------------------------------------------
# 1-3. Density map + cluster discovery (YOLC LSM, adapted to detections)
# ----------------------------------------------------------------------------------------------
def density_points(dets: Dets, cfg: ClusterCfg):
    """Centres + weights of coarse detections used for density. Tiny objects weigh most."""
    m = dets.conf >= cfg.density_conf
    b = dets.xyxy[m]
    if len(b) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    # NMS-free heads can emit the same object under two classes: count each object once.
    try:
        import torchvision
        keep = torchvision.ops.nms(torch.from_numpy(b).float(), torch.from_numpy(dets.conf[m]).float(), 0.7).numpy()
        b = b[keep]
    except Exception:
        pass
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    size = np.sqrt(np.clip(w * h, 1.0, None))
    wt = np.clip(cfg.tiny_ref / size, 0.0, 1.0).astype(np.float32)
    ctr = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1).astype(np.float32)
    return ctr, wt


def density_grid(ctr, wt, W: int, H: int, cfg: ClusterCfg) -> np.ndarray:
    if W >= H:
        gx, gy = cfg.grid_long, max(1, round(cfg.grid_long * H / W))
    else:
        gy, gx = cfg.grid_long, max(1, round(cfg.grid_long * W / H))
    grid = np.zeros((gy, gx), np.float32)
    if len(wt):
        ix = np.clip((ctr[:, 0] / W * gx).astype(int), 0, gx - 1)
        iy = np.clip((ctr[:, 1] / H * gy).astype(int), 0, gy - 1)
        np.add.at(grid, (iy, ix), wt)
    return grid


def find_clusters(grid: np.ndarray, W: int, H: int, cfg: ClusterCfg) -> list[Window]:
    if grid.size == 0 or grid.max() <= 0:
        return []
    thr = max(cfg.cell_min, cfg.cell_rel * float(grid.max()))
    active = grid >= thr
    if cfg.top_cells and active.sum() > cfg.top_cells:
        kth = np.sort(grid.ravel())[::-1][cfg.top_cells - 1]
        active &= grid >= kth
    if not active.any():
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(active.astype(np.uint8), connectivity=8)
    gy, gx = grid.shape
    cw, ch = W / gx, H / gy
    out = []
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        ys, xs = np.nonzero(lab == i)
        wts = grid[ys, xs]
        mass = float(wts.sum())
        if mass < cfg.min_cluster_mass:
            continue
        out.append(Window(x * cw, y * ch, (x + w) * cw, (y + h) * ch, mass,
                          cx=float(((xs + 0.5) * cw * wts).sum() / mass), cy=float(((ys + 0.5) * ch * wts).sum() / mass)))
    out.sort(key=lambda c: -c.mass)
    return out[: cfg.top_k]


# ----------------------------------------------------------------------------------------------
# 4. Windows: expand, enforce zoom, split large clusters into tiles
# ----------------------------------------------------------------------------------------------
def _spans(center: float, length: float, limit: float, max_len: float, overlap: float):
    length = min(length, limit)
    s = min(max(center - length / 2, 0.0), limit - length)
    if length <= max_len + 1e-6:
        return [(s, s + length)]
    n = max(2, math.ceil((length - max_len * overlap) / (max_len * (1 - overlap))))
    step = (length - max_len) / (n - 1)
    return [(s + i * step, s + i * step + max_len) for i in range(n)]


def _window_mass(win: Window, ctr: np.ndarray, wt: np.ndarray) -> float:
    if len(wt) == 0:
        return 0.0
    m = (ctr[:, 0] >= win.x1) & (ctr[:, 0] < win.x2) & (ctr[:, 1] >= win.y1) & (ctr[:, 1] < win.y2)
    return float(wt[m].sum())


def crop_geometry(W: int, H: int, cfg: ClusterCfg):
    gscale = cfg.imgsz / max(W, H)                          # network px per native px (global pass)
    crop_scale = min(gscale * cfg.zoom, cfg.max_native_scale)
    max_side = cfg.crop_imgsz / crop_scale                   # largest crop side (native px) at that zoom
    return gscale, crop_scale, max_side


def finalize_windows(cands: list[Window], ctr, wt, W, H, crop_scale, cfg: ClusterCfg, cap: int | None):
    for w in cands:
        w.mass = _window_mass(w, ctr, wt)
    cands = [w for w in cands if w.mass >= cfg.cell_min] if cap is not None else cands
    cands.sort(key=lambda w: -w.mass)
    kept: list[Window] = []
    for w in cands:  # drop windows mostly contained in an already chosen one
        if any(_inter(w, k) / (w.area + 1e-9) >= 0.85 for k in kept):
            continue
        kept.append(w)
        if cap is not None and len(kept) >= cap:
            break
    for w in kept:
        w.x1, w.y1 = max(0.0, math.floor(w.x1)), max(0.0, math.floor(w.y1))
        w.x2, w.y2 = min(float(W), math.ceil(w.x2)), min(float(H), math.ceil(w.y2))
        side = max(w.x2 - w.x1, w.y2 - w.y1)
        w.imgsz = int(min(max(ceil32(side * crop_scale), 128), ceil32(cfg.crop_imgsz)))
        w.scale = w.imgsz / side
    return kept


def _inter(a: Window, b: Window) -> float:
    return max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))


def plan_cluster_windows(clusters, ctr, wt, W, H, cfg: ClusterCfg) -> list[Window]:
    gscale, crop_scale, max_side = crop_geometry(W, H, cfg)
    if crop_scale <= gscale * 1.05:   # no resolution gain possible -> nothing to refine
        return []
    min_side = cfg.min_crop_frac * max_side
    cands = []
    for c in clusters:
        w = max((c.x2 - c.x1) * cfg.expand, min_side)
        h = max((c.y2 - c.y1) * cfg.expand, min_side)
        # Centre on the density centroid, but keep the whole cluster box inside the window.
        cx = c.cx if c.cx is not None else (c.x1 + c.x2) / 2
        cy = c.cy if c.cy is not None else (c.y1 + c.y2) / 2
        cx = min(max(cx, c.x2 - w / 2), c.x1 + w / 2) if w >= c.x2 - c.x1 else (c.x1 + c.x2) / 2
        cy = min(max(cy, c.y2 - h / 2), c.y1 + h / 2) if h >= c.y2 - c.y1 else (c.y1 + c.y2) / 2
        for xs in _spans(cx, w, W, max_side, cfg.tile_overlap):
            for ys in _spans(cy, h, H, max_side, cfg.tile_overlap):
                cands.append(Window(xs[0], ys[0], xs[1], ys[1]))
    return finalize_windows(cands, ctr, wt, W, H, crop_scale, cfg, cap=cfg.max_crops)


def plan_uniform_tiles(W, H, cfg: ClusterCfg) -> list[Window]:
    """SAHI-style baseline: tile the whole image at the same zoom (for comparison)."""
    gscale, crop_scale, max_side = crop_geometry(W, H, cfg)
    if crop_scale <= gscale * 1.05:
        return []
    cands = [Window(xs[0], ys[0], xs[1], ys[1])
             for xs in _spans(W / 2, W, W, max_side, cfg.tile_overlap)
             for ys in _spans(H / 2, H, H, max_side, cfg.tile_overlap)]
    return finalize_windows(cands, np.zeros((0, 2)), np.zeros(0), W, H, crop_scale, cfg, cap=None)


# ----------------------------------------------------------------------------------------------
# 6. Fusion
# ----------------------------------------------------------------------------------------------
def _inner_bounds(win: Window, W: int, H: int, edge: float):
    l = win.x1 + edge if win.x1 > 0.5 else -1e9
    t = win.y1 + edge if win.y1 > 0.5 else -1e9
    r = win.x2 - edge if win.x2 < W - 0.5 else 1e9
    b = win.y2 - edge if win.y2 < H - 0.5 else 1e9
    return l, t, r, b


def _box_size(xyxy: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]), 0, None))


def _inside(xyxy: np.ndarray, bounds) -> np.ndarray:
    l, t, r, b = bounds
    return (xyxy[:, 0] >= l) & (xyxy[:, 1] >= t) & (xyxy[:, 2] <= r) & (xyxy[:, 3] <= b)


def cross_source_nms(d: Dets, src: np.ndarray, thr: float) -> np.ndarray:
    """Class-aware greedy NMS where a box only suppresses boxes from OTHER passes."""
    keep_all = np.zeros(len(d), bool)
    for c in np.unique(d.cls):
        idx = np.nonzero(d.cls == c)[0]
        if len(np.unique(src[idx])) <= 1:
            keep_all[idx] = True
            continue
        order = idx[np.argsort(-d.conf[idx], kind="stable")]
        iou = box_iou(d.xyxy[order], d.xyxy[order])
        s = src[order]
        sup = (iou > thr) & (s[:, None] != s[None, :])
        keep = np.ones(len(order), bool)
        for i in range(len(order)):
            if keep[i]:
                keep[i + 1:] &= ~sup[i, i + 1:]
        keep_all[order[keep]] = True
    return keep_all


def fuse(coarse: Dets, refined: list[Dets], windows: list[Window], W: int, H: int, cfg: ClusterCfg) -> Dets:
    if not windows:
        return coarse
    if cfg.fuse == "yolc":  # faithful YOLC: replace coarse boxes fully inside a region, no NMS
        keep = np.ones(len(coarse), bool)
        for w in windows:
            keep &= ~_inside(coarse.xyxy, (w.x1, w.y1, w.x2, w.y2))
        out = Dets.cat([coarse.select(keep)] + refined)
    else:
        parts, srcs = [], []
        keep_c = np.ones(len(coarse), bool)
        size_aware = cfg.fuse == "yolc+" and cfg.keep_large > 0
        if size_aware:
            big_native = cfg.keep_large / (cfg.imgsz / max(W, H))   # threshold in original-image px
            # hysteresis: protect global boxes from 0.8x the threshold, drop crop boxes from 1.0x;
            # objects in the overlap band may come from either pass and cross-source NMS keeps one.
            keep_big_c = _box_size(coarse.xyxy) >= 0.8 * big_native
        for i, (w, r) in enumerate(zip(windows, refined)):
            edge = cfg.edge_net / w.scale
            bounds = _inner_bounds(w, W, H, edge)
            if cfg.fuse == "yolc+":
                keep_c &= ~_inside(coarse.xyxy, bounds)   # replaced by the crop
                r = r.select(_inside(r.xyxy, bounds))     # drop truncated crop boxes
                if size_aware:
                    r = r.select(_box_size(r.xyxy) < big_native)
            parts.append(r)
            srcs.append(np.full(len(r), i + 1))
        if size_aware:
            keep_c |= keep_big_c
        parts.insert(0, coarse.select(keep_c))
        srcs.insert(0, np.zeros(int(keep_c.sum())))
        out = Dets.cat(parts)
        src = np.concatenate(srcs) if len(out) else np.zeros(0)
        out = out.select(cross_source_nms(out, src, cfg.fuse_iou))
    order = np.argsort(-out.conf, kind="stable")[: cfg.max_det]
    return out.select(order)


# ----------------------------------------------------------------------------------------------
# Full YOLC-style inference
# ----------------------------------------------------------------------------------------------
def parse_scales(spec) -> list[float]:
    if isinstance(spec, (int, float)):
        return [float(spec)]
    vals = [float(x) for x in re.split(r"[,/+;\s]+", str(spec).strip()) if x]
    return vals or [1.0]


def weighted_box_fusion(parts: list[Dets], iou_thr: float, n_models: int) -> Dets:
    """Class-wise WBF (Solovyev et al.): clusters overlapping boxes across passes and averages them,
    weighted by score. Fused score = mean score * min(#boxes, n_models) / n_models, so boxes that only
    one pass found are down-weighted."""
    allb = Dets.cat(parts)
    if not len(allb):
        return allb
    out_xyxy, out_conf, out_cls = [], [], []
    for c in np.unique(allb.cls):
        m = allb.cls == c
        b, sc = allb.xyxy[m].astype(np.float64), allb.conf[m].astype(np.float64)
        order = np.argsort(-sc, kind="stable")
        n = len(order)
        acc = np.zeros((n, 4))      # score-weighted box sums
        wsum = np.zeros(n)
        cnt = np.zeros(n)
        fused = np.zeros((n, 4))
        k = 0
        for i in order:
            bi, si = b[i], sc[i]
            if k:
                f = fused[:k]
                lt = np.maximum(f[:, :2], bi[:2])
                rb = np.minimum(f[:, 2:], bi[2:])
                wh = np.clip(rb - lt, 0, None)
                inter = wh[:, 0] * wh[:, 1]
                iou = inter / ((f[:, 2] - f[:, 0]) * (f[:, 3] - f[:, 1]) + (bi[2] - bi[0]) * (bi[3] - bi[1])
                               - inter + 1e-9)
                j = int(iou.argmax())
                if iou[j] > iou_thr:
                    acc[j] += si * bi
                    wsum[j] += si
                    cnt[j] += 1
                    fused[j] = acc[j] / wsum[j]
                    continue
            acc[k], wsum[k], cnt[k], fused[k] = si * bi, si, 1, bi
            k += 1
        conf = (wsum[:k] / cnt[:k]) * np.minimum(cnt[:k], n_models) / n_models
        out_xyxy.append(fused[:k].astype(np.float32))
        out_conf.append(conf.astype(np.float32))
        out_cls.append(np.full(k, c, np.int64))
    return Dets(np.concatenate(out_xyxy), np.concatenate(out_conf), np.concatenate(out_cls))


def nms_merge(parts: list[Dets], iou_thr: float) -> Dets:
    allb = Dets.cat(parts)
    if not len(allb):
        return allb
    import torchvision
    keep = torchvision.ops.batched_nms(torch.from_numpy(allb.xyxy).float(), torch.from_numpy(allb.conf).float(),
                                       torch.from_numpy(allb.cls), iou_thr).numpy()
    return allb.select(keep)


def detect_tta(det: Detector, img: np.ndarray, imgsz: int, cfg: ClusterCfg, crop: bool = False):
    """One image through all configured scales (+ flips), merged. Returns (Dets, number_of_passes)."""
    use = (not crop) or cfg.ms_crops
    scales = parse_scales(cfg.scales) if use else [1.0]
    flip = cfg.flip and use
    if scales == [1.0] and not flip:
        return det(img, imgsz, cfg.conf), 1
    W = img.shape[1]
    parts = []
    flipped = np.ascontiguousarray(img[:, ::-1]) if flip else None
    for sc in scales:
        sz = max(64, ceil32(imgsz * sc))
        parts.append(det(img, sz, cfg.conf))
        if flip:
            d = det(flipped, sz, cfg.conf)
            if len(d):
                x1 = W - d.xyxy[:, 2]
                x2 = W - d.xyxy[:, 0]
                d.xyxy[:, 0], d.xyxy[:, 2] = x1, x2
            parts.append(d)
    merged = weighted_box_fusion(parts, cfg.ms_iou, len(parts)) if cfg.ms_merge == "wbf" \
        else nms_merge(parts, cfg.ms_iou)
    order = np.argsort(-merged.conf, kind="stable")[: cfg.max_det]
    return merged.select(order), len(parts)


def global_pass(det: Detector, img: np.ndarray, cfg: ClusterCfg):
    """Returns (Dets, number_of_passes)."""
    return detect_tta(det, img, cfg.imgsz, cfg)


def global_key(cfg: ClusterCfg):
    sc = tuple(parse_scales(cfg.scales))
    if sc == (1.0,) and not cfg.flip:   # no TTA: merge settings are irrelevant
        return (cfg.imgsz, sc, False, None, None, cfg.conf, cfg.max_det)
    return (cfg.imgsz, sc, cfg.flip, cfg.ms_merge, cfg.ms_iou, cfg.conf, cfg.max_det)


def refine_pass(det: Detector, img: np.ndarray, coarse: Dets, cfg: ClusterCfg, mode: str = "cluster",
                n_global: int = 1) -> FrameResult:
    H, W = img.shape[:2]
    ctr, wt = density_points(coarse, cfg)
    grid = density_grid(ctr, wt, W, H, cfg)
    if mode == "tiles":
        windows = plan_uniform_tiles(W, H, cfg)
    else:
        windows = plan_cluster_windows(find_clusters(grid, W, H, cfg), ctr, wt, W, H, cfg)
    refined = []
    n_passes = n_global
    for w in windows:
        x1, y1, x2, y2 = int(w.x1), int(w.y1), int(w.x2), int(w.y2)
        crop = np.ascontiguousarray(img[y1:y2, x1:x2])
        r, n = detect_tta(det, crop, w.imgsz, cfg, crop=True)
        n_passes += n
        if len(r):
            r.xyxy[:, [0, 2]] += x1
            r.xyxy[:, [1, 3]] += y1
        refined.append(r)
    out = fuse(coarse, refined, windows, W, H, cfg)
    return FrameResult(out, windows, grid, n_passes)


def yolc_infer(det: Detector, img: np.ndarray, cfg: ClusterCfg) -> FrameResult:
    coarse, n = global_pass(det, img, cfg)
    return refine_pass(det, img, coarse, cfg, n_global=n)


# ----------------------------------------------------------------------------------------------
# Evaluation (mirrors Ultralytics' matching + 101-point AP so numbers are comparable to model.val())
# ----------------------------------------------------------------------------------------------
IOUV = np.linspace(0.5, 0.95, 10)


def match_predictions(pred_cls, gt_cls, iou):
    correct = np.zeros((len(pred_cls), len(IOUV)), bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return correct
    iou = iou * (gt_cls[:, None] == pred_cls[None, :])  # (ngt, npred)
    for i, t in enumerate(IOUV):
        matches = np.array(np.nonzero(iou >= t)).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


def _trapz(y, x):
    return (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(y, x)


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return _trapz(np.interp(x, mrec, mpre), x)


def _smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def ap_per_class(tp, conf, pred_cls, target_cls, nc, eps=1e-16):
    """Uses Ultralytics' own implementation when importable (identical numbers), else a local copy."""
    try:
        from ultralytics.utils.metrics import ap_per_class as _u_ap
        out = _u_ap(tp, conf, pred_cls, target_cls)
        p_u, r_u, ap_u, uc = out[2], out[3], out[5], out[6]
        p, r, ap = np.zeros(nc), np.zeros(nc), np.zeros((nc, tp.shape[1]))
        p[uc], r[uc], ap[uc] = p_u, r_u, ap_u
        return p, r, ap, np.bincount(target_cls.astype(int), minlength=nc)
    except Exception:
        pass
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    x = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, tp.shape[1]))
    p_curve, r_curve = np.zeros((nc, 1000)), np.zeros((nc, 1000))
    n_gt = np.bincount(target_cls.astype(int), minlength=nc)
    for c in range(nc):
        m = pred_cls == c
        n_l, n_p = n_gt[c], m.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[m]).cumsum(0)
        tpc = tp[m].cumsum(0)
        recall = tpc / (n_l + eps)
        precision = tpc / (tpc + fpc)
        r_curve[c] = np.interp(-x, -conf[m], recall[:, 0], left=0)
        p_curve[c] = np.interp(-x, -conf[m], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[c, j] = compute_ap(recall[:, j], precision[:, j])
    present = n_gt > 0
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    k = _smooth(f1[present].mean(0), 0.1).argmax() if present.any() else 0
    return p_curve[:, k], r_curve[:, k], ap, n_gt


class Evaluator:
    def __init__(self, nc: int):
        self.nc = nc
        self.stats = {"tp": [], "conf": [], "cls": []}
        self.gt_cls = []
        self.passes = 0
        self.time = 0.0
        self.images = 0

    def add(self, dets: Dets, gt_xyxy, gt_cls, passes: int, dt: float):
        self.stats["tp"].append(match_predictions(dets.cls, gt_cls, box_iou(gt_xyxy, dets.xyxy)))
        self.stats["conf"].append(dets.conf)
        self.stats["cls"].append(dets.cls)
        self.gt_cls.append(gt_cls)
        self.passes += passes
        self.time += dt
        self.images += 1

    def result(self):
        tp = np.concatenate(self.stats["tp"]) if self.stats["tp"] else np.zeros((0, 10), bool)
        conf = np.concatenate(self.stats["conf"]) if self.stats["conf"] else np.zeros(0)
        pcls = np.concatenate(self.stats["cls"]) if self.stats["cls"] else np.zeros(0)
        tcls = np.concatenate(self.gt_cls) if self.gt_cls else np.zeros(0)
        p, r, ap, n_gt = ap_per_class(tp.astype(float), conf, pcls, tcls, self.nc)
        present = n_gt > 0
        return dict(
            P=float(p[present].mean()) if present.any() else 0.0,
            R=float(r[present].mean()) if present.any() else 0.0,
            mAP50=float(ap[present, 0].mean()) if present.any() else 0.0,
            mAP50_95=float(ap[present].mean()) if present.any() else 0.0,
            per_class={int(c): dict(P=float(p[c]), R=float(r[c]), mAP50=float(ap[c, 0]),
                                    mAP50_95=float(ap[c].mean()), instances=int(n_gt[c]))
                       for c in range(self.nc) if n_gt[c] > 0},
            passes_per_img=self.passes / max(self.images, 1),
            ms_per_img=1000 * self.time / max(self.images, 1),
            images=self.images, instances=int(n_gt.sum()))


class CocoEvaluator:
    """Official-style COCO evaluation against a VisDrone COCO json, matching YOLC's protocol:
    pycocotools COCOeval, maxDets=(100, 300, 1000) so AP is reported at 1000 detections, and VisDrone
    'ignored regions' kept as iscrowd=1 boxes, so detections on them are not counted as false positives.
    Use the json shipped with YOLC: annotations/VisDrone2019-DET_val_coco.json.
    """

    # YOLC paper, Table I (VisDrone val, HRNet backbone)
    YOLC_REF = [("YOLC k=2 (paper)", 37.8, 61.7, 39.4, 30.5),
                ("YOLC k=3 tuned (paper)", 38.3, 62.3, 40.1, 31.7),
                ("YOLC k=2 multi-scale (paper)", 39.6, 63.7, 41.6, 32.8)]

    def __init__(self, ann_file: str, cat_offset: int = 1):
        try:
            from pycocotools.coco import COCO
        except ImportError:
            sys.exit("--coco-eval needs pycocotools:  pip install pycocotools")
        with open(ann_file) as f:
            d = json.load(f)
        # pycocotools' numpy loader needs integer image ids; VisDrone jsons often use strings
        self.stem2id, remap = {}, {}
        for i, im in enumerate(d["images"]):
            remap[im["id"]] = i + 1
            self.stem2id[os.path.splitext(os.path.basename(im["file_name"]))[0]] = i + 1
            im["id"] = i + 1
        for a in d["annotations"]:
            a["image_id"] = remap[a["image_id"]]
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.gt = COCO()
            self.gt.dataset = d
            self.gt.createIndex()
        self.cat_ids = sorted(c["id"] for c in d["categories"])
        self.cat_offset = cat_offset   # YOLO class 0 -> category_id 1
        self.rows: dict[str, list[np.ndarray]] = {}
        self.img_ids: set[int] = set()
        self.missing = 0

    def add(self, variant: str, img_path: str, dets: Dets):
        iid = self.stem2id.get(Path(img_path).stem)
        if iid is None:
            self.missing += 1
            return
        self.img_ids.add(iid)
        if len(dets):
            xywh = dets.xyxy.astype(np.float64).copy()
            xywh[:, 2:] -= xywh[:, :2]
            arr = np.column_stack([np.full(len(dets), iid, np.float64), xywh, dets.conf.astype(np.float64),
                                   dets.cls.astype(np.float64) + self.cat_offset])
            self.rows.setdefault(variant, []).append(arr)
        else:
            self.rows.setdefault(variant, [])

    def evaluate(self, variant: str) -> dict:
        import contextlib
        import io
        from pycocotools.cocoeval import COCOeval
        rows = self.rows.get(variant) or []
        if not rows:
            return dict(AP=0.0, AP50=0.0, AP75=0.0, APs=0.0, APm=0.0, APl=0.0)
        arr = np.concatenate(rows)
        self.rows[variant] = []  # free memory
        with contextlib.redirect_stdout(io.StringIO()):
            dt = self.gt.loadRes(arr)
            ev = COCOeval(self.gt, dt, "bbox")
            ev.params.imgIds = sorted(self.img_ids)
            ev.params.catIds = self.cat_ids
            ev.params.maxDets = [100, 300, 1000]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        st = ev.stats
        return dict(AP=100 * st[0], AP50=100 * st[1], AP75=100 * st[2], APs=100 * st[3], APm=100 * st[4],
                    APl=100 * st[5])


# ----------------------------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------------------------
def img2label_path(p: str) -> str:
    for sep in ("/", "\\"):
        sa, sb = f"{sep}images{sep}", f"{sep}labels{sep}"
        if sa in p:
            p = sb.join(p.rsplit(sa, 1))
            break
    return os.path.splitext(p)[0] + ".txt"


def load_gt(img_path: str, W: int, H: int):
    lp = img2label_path(img_path)
    if not os.path.isfile(lp):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    rows = []
    with open(lp) as f:
        for line in f:
            v = line.split()
            if len(v) >= 5:
                rows.append([float(x) for x in v[:5]])
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    a = np.array(rows, np.float32)
    cx, cy, w, h = a[:, 1] * W, a[:, 2] * H, a[:, 3] * W, a[:, 4] * H
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    return xyxy, a[:, 0].astype(np.int64)


def resolve_source(source: str, data_yaml: str | None) -> list[str]:
    if source in ("train", "val", "test"):
        if not data_yaml or not os.path.isfile(data_yaml):
            sys.exit(f"--source {source} needs --data pointing to the dataset yaml")
        with open(data_yaml) as f:
            d = yaml.safe_load(f)
        root = Path(d.get("path") or Path(data_yaml).parent)
        split = d.get(source)
        if split is None:
            sys.exit(f"'{source}' split not found in {data_yaml}")
        splits = split if isinstance(split, list) else [split]
        files = []
        for s in splits:
            p = Path(s)
            p = p if p.is_absolute() else root / p
            files += resolve_source(str(p), None)
        return files
    p = Path(source)
    if p.is_dir():
        return sorted(str(x) for x in p.rglob("*") if x.suffix.lower() in IMG_EXTS)
    if p.suffix.lower() == ".txt" and p.is_file():
        base = p.parent
        out = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                q = Path(line)
                out.append(str(q if q.is_absolute() else (base / q).resolve()))
        return out
    if p.is_file():
        return [str(p)]
    files = sorted(glob.glob(source, recursive=True))
    if not files:
        sys.exit(f"No files found for --source {source}")
    return files


def increment_dir(base: Path) -> Path:
    if not base.exists():
        return base
    for i in range(2, 10000):
        p = Path(f"{base}{i}")
        if not p.exists():
            return p
    return base


def color_for(c: int):
    palette = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
               (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0)]
    return palette[int(c) % len(palette)]


def draw(img: np.ndarray, res: FrameResult, names: dict, show_density: bool = False, label_conf: bool = False):
    out = img.copy()
    H, W = out.shape[:2]
    lw = max(1, round(max(W, H) / 1000))
    if show_density and res.grid is not None and res.grid.max() > 0:
        g = (255 * res.grid / res.grid.max()).astype(np.uint8)
        heat = cv2.applyColorMap(cv2.resize(g, (W, H), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_JET)
        out = cv2.addWeighted(out, 0.7, heat, 0.3, 0)
    for (x1, y1, x2, y2), c, s in zip(res.dets.xyxy.astype(int), res.dets.cls, res.dets.conf):
        cv2.rectangle(out, (x1, y1), (x2, y2), color_for(c), lw)
        if label_conf:
            cv2.putText(out, f"{names.get(int(c), c)} {s:.2f}", (x1, max(0, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * lw, color_for(c), max(1, lw - 1), cv2.LINE_AA)
    for i, w in enumerate(res.windows):
        p1, p2 = (int(w.x1), int(w.y1)), (int(w.x2) - 1, int(w.y2) - 1)
        cv2.rectangle(out, p1, p2, (0, 255, 255), 2 * lw + 1)
        cv2.putText(out, f"crop{i} {w.scale:.2f}x m={w.mass:.0f}", (p1[0] + 4, p1[1] + 18 * lw),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * lw, (0, 255, 255), lw + 1, cv2.LINE_AA)
    cv2.putText(out, f"{len(res.dets)} dets | {res.n_passes} passes", (8, 28 * lw), cv2.FONT_HERSHEY_SIMPLEX,
                0.8 * lw, (255, 255, 255), lw + 1, cv2.LINE_AA)
    return out


def save_yolo_txt(path: Path, d: Dets, W: int, H: int):
    with open(path, "w") as f:
        for (x1, y1, x2, y2), c, s in zip(d.xyxy, d.cls, d.conf):
            f.write(f"{int(c)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                    f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f} {s:.5f}\n")


def save_visdrone_txt(path: Path, d: Dets):
    # Official VisDrone-DET format: left,top,width,height,score,category(1..10),truncation,occlusion
    with open(path, "w") as f:
        for (x1, y1, x2, y2), c, s in zip(d.xyxy, d.cls, d.conf):
            f.write(f"{int(round(x1))},{int(round(y1))},{int(round(x2 - x1))},{int(round(y2 - y1))},"
                    f"{s:.4f},{int(c) + 1},-1,-1\n")


# ----------------------------------------------------------------------------------------------
# Modes
# ----------------------------------------------------------------------------------------------
def parse_sweep(spec: str | None, base: ClusterCfg) -> list[tuple[str, ClusterCfg]]:
    if not spec:
        return [("cluster", base)]
    keys, values = [], []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=")
        k = k.strip()
        if not hasattr(base, k):
            sys.exit(f"Unknown sweep key '{k}'. Valid: {', '.join(asdict(base).keys())}")
        t = type(getattr(base, k))
        keys.append(k)
        if t is bool:
            vals = [x.strip().lower() in ("1", "true", "yes", "on") for x in v.split(",")]
        else:
            vals = [t(x) for x in v.split(",")]
        values.append(list(dict.fromkeys(vals)))  # drop duplicates (they would share one evaluator)
    out = []
    for combo in itertools.product(*values):
        c = copy.copy(base)
        for k, v in zip(keys, combo):
            setattr(c, k, v)
        out.append(("cluster[" + ",".join(f"{k}={v}" for k, v in zip(keys, combo)) + "]", c))
    return out


def run_eval(det: Detector, files: list[str], cfg: ClusterCfg, args):
    nc = len(det.names)
    cfg = copy.copy(cfg)
    cfg.conf = args.eval_conf
    variants = parse_sweep(args.sweep, cfg)
    if args.eval_tiles:
        variants.append(("tiles(uniform)", cfg))
    # Full-image rows: plain single-scale baseline + one row per distinct multi-scale setting
    plain = copy.copy(cfg)
    plain.scales, plain.flip = "1", False
    gcfgs = {global_key(plain): ("global", plain)}
    for c in [cfg] + [vc for _, vc in variants]:
        k = global_key(c)
        if k not in gcfgs:
            tag = "/".join(f"{x:g}" for x in parse_scales(c.scales)) + ("+flip" if c.flip else "")
            gcfgs[k] = (f"global[ms {tag} {c.ms_merge}]", c)
    evals = {name: Evaluator(nc) for name, _ in gcfgs.values()}
    for name, _ in variants:
        if name in evals:
            sys.exit(f"Duplicate variant name '{name}' - check --sweep")
        evals[name] = Evaluator(nc)

    coco = CocoEvaluator(args.coco_eval) if args.coco_eval else None
    print(f"Evaluating {len(files)} images | imgsz={cfg.imgsz} conf={cfg.conf} max_det={cfg.max_det} "
          f"| variants: {', '.join(evals)}" + (f" | + COCO eval vs {args.coco_eval}" if coco else ""))
    det(np.zeros((cfg.imgsz, cfg.imgsz, 3), np.uint8), cfg.imgsz, cfg.conf)  # warm-up
    t_start = time.time()
    for i, f in enumerate(files):
        img = cv2.imread(f)
        if img is None:
            print(f"  ! cannot read {f}")
            continue
        H, W = img.shape[:2]
        gt_xyxy, gt_cls = load_gt(f, W, H)
        gres = {}
        for k, (gname, gc) in gcfgs.items():
            t0 = time.perf_counter()
            d, n = global_pass(det, img, gc)
            dt = time.perf_counter() - t0
            gres[k] = (d, n, dt)
            evals[gname].add(d, gt_xyxy, gt_cls, n, dt)
            if coco:
                coco.add(gname, f, d)
        for name, vc in variants:
            coarse, n_g, t_global = gres[global_key(vc)]
            t1 = time.perf_counter()
            res = refine_pass(det, img, coarse, vc, mode="tiles" if name.startswith("tiles") else "cluster",
                              n_global=n_g)
            evals[name].add(res.dets, gt_xyxy, gt_cls, res.n_passes, t_global + time.perf_counter() - t1)
            if coco:
                coco.add(name, f, res.dets)
        if (i + 1) % 25 == 0 or i + 1 == len(files):
            el = time.time() - t_start
            print(f"  {i + 1}/{len(files)}  ({el:.0f}s, ETA {el / (i + 1) * (len(files) - i - 1):.0f}s)", flush=True)

    results = {k: e.result() for k, e in evals.items()}
    base = results["global"]
    print("\n" + "=" * 98)
    print(f"{'variant':<44}{'P':>8}{'R':>8}{'mAP50':>9}{'mAP50-95':>10}{'d50-95':>9}{'passes':>8}{'ms/img':>9}")
    print("-" * 98)
    for k, r in results.items():
        d = r["mAP50_95"] - base["mAP50_95"]
        print(f"{k:<44}{r['P']:>8.3f}{r['R']:>8.3f}{r['mAP50']:>9.3f}{r['mAP50_95']:>10.3f}"
              f"{d:>+9.3f}{r['passes_per_img']:>8.2f}{r['ms_per_img']:>9.1f}")
    print("=" * 98)

    best = max((k for k in results if not k.startswith("global")), key=lambda k: results[k]["mAP50_95"],
               default=None)
    if best:
        print(f"\nPer-class mAP50-95: global vs best = {best}")
        print(f"{'class':<18}{'instances':>10}{'global':>9}{'best':>9}{'delta':>9}")
        for c, pc in base["per_class"].items():
            cc = results[best]["per_class"].get(c, {"mAP50_95": 0.0})
            print(f"{det.names[c]:<18}{pc['instances']:>10}{pc['mAP50_95']:>9.3f}{cc['mAP50_95']:>9.3f}"
                  f"{cc['mAP50_95'] - pc['mAP50_95']:>+9.3f}")

    coco_results = {}
    if coco:
        if coco.missing:
            print(f"\n! {coco.missing} image(s) not found in {args.coco_eval} (matched by file name) - skipped")
        print(f"\nCOCO evaluation (pycocotools, maxDets=1000, VisDrone ignored regions as crowd) on "
              f"{len(coco.img_ids)} images - this is the protocol of the YOLC paper:")
        print("=" * 98)
        print(f"{'variant':<44}{'AP':>8}{'AP50':>8}{'AP75':>8}{'APs':>8}{'APm':>8}{'APl':>8}")
        print("-" * 98)
        for k in results:
            t0 = time.perf_counter()
            r = coco.evaluate(k)
            coco_results[k] = r
            print(f"{k:<44}{r['AP']:>8.1f}{r['AP50']:>8.1f}{r['AP75']:>8.1f}{r['APs']:>8.1f}{r['APm']:>8.1f}"
                  f"{r['APl']:>8.1f}   ({time.perf_counter() - t0:.0f}s)", flush=True)
        print("-" * 98)
        for name, ap, ap50, ap75, aps in CocoEvaluator.YOLC_REF:
            print(f"{name:<44}{ap:>8.1f}{ap50:>8.1f}{ap75:>8.1f}{aps:>8.1f}{'-':>8}{'-':>8}")
        print("=" * 98)
        if len(coco.img_ids) < len(coco.gt.getImgIds()):
            print(f"Note: only {len(coco.img_ids)}/{len(coco.gt.getImgIds())} annotated images evaluated, "
                  "so the paper rows are not directly comparable.")

    save_dir = increment_dir(Path(args.project) / f"{args.name}_eval")
    save_dir.mkdir(parents=True, exist_ok=True)
    payload = {"weights": args.weights, "source": args.source, "base_cfg": asdict(cfg),
               "variants": {n: asdict(c) for n, c in variants}, "results": results, "best": best,
               "coco_results": coco_results}
    (save_dir / "eval_results.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {save_dir / 'eval_results.json'}")
    print("Note: 'global' reproduces `yolo val ... batch=1` at the same max_det (multi-label NMS, val letterbox). "
          "Ultralytics val defaults to max_det=300, which can score slightly lower on crowded VisDrone frames.")


def run_predict(det: Detector, files: list[str], cfg: ClusterCfg, args):
    save_dir = increment_dir(Path(args.project) / args.name)
    save_dir.mkdir(parents=True, exist_ok=True)
    if args.save_txt:
        (save_dir / "labels").mkdir(exist_ok=True)
    if args.save_visdrone:
        (save_dir / "visdrone").mkdir(exist_ok=True)
    print(f"Saving to {save_dir} | imgsz={cfg.imgsz} zoom={cfg.zoom} top_k={cfg.top_k} fuse={cfg.fuse} "
          f"keep_large={cfg.keep_large} scales={cfg.scales} flip={cfg.flip}")
    det(np.zeros((cfg.imgsz, cfg.imgsz, 3), np.uint8), cfg.imgsz, cfg.conf)  # warm-up

    tot_t, tot_n = 0.0, 0
    for f in files:
        ext = Path(f).suffix.lower()
        if ext in VID_EXTS:
            cap = cv2.VideoCapture(f)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(save_dir / (Path(f).stem + "_yolc.mp4")),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            k = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t0 = time.perf_counter()
                res = yolc_infer(det, frame, cfg)
                tot_t += time.perf_counter() - t0
                tot_n += 1
                writer.write(draw(frame, res, det.names, args.show_density, args.show_conf))
                if args.save_txt:
                    save_yolo_txt(save_dir / "labels" / f"{Path(f).stem}_{k:06d}.txt", res.dets, W, H)
                k += 1
                if k % 50 == 0:
                    print(f"  {Path(f).name}: {k} frames, {1000 * tot_t / tot_n:.1f} ms/frame", flush=True)
            cap.release()
            writer.release()
            continue
        img = cv2.imread(f)
        if img is None:
            print(f"  ! cannot read {f}")
            continue
        H, W = img.shape[:2]
        t0 = time.perf_counter()
        res = yolc_infer(det, img, cfg)
        dt = time.perf_counter() - t0
        tot_t += dt
        tot_n += 1
        stem = Path(f).stem
        if args.save_vis:
            cv2.imwrite(str(save_dir / f"{stem}.jpg"), draw(img, res, det.names, args.show_density, args.show_conf))
        if args.save_txt:
            save_yolo_txt(save_dir / "labels" / f"{stem}.txt", res.dets, W, H)
        if args.save_visdrone:
            save_visdrone_txt(save_dir / "visdrone" / f"{stem}.txt", res.dets)
        if args.verbose:
            print(f"  {Path(f).name}: {len(res.dets)} dets, {len(res.windows)} crops, {1000 * dt:.1f} ms")
    if tot_n:
        print(f"Done: {tot_n} frames, {1000 * tot_t / tot_n:.1f} ms/frame average. Results in {save_dir}")


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def build_argparser():
    d = ClusterCfg()
    ap = argparse.ArgumentParser(description="YOLC-style cluster inference for Ultralytics YOLO26",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--data", default=DEFAULT_DATA, help="dataset yaml (for --source train/val/test)")
    ap.add_argument("--source", default="val", help="image/dir/glob/video/.txt list, or train|val|test")
    ap.add_argument("--device", default=None, help="'0', 'cpu', ... (auto if omitted)")
    ap.add_argument("--no-half", action="store_true", help="disable FP16 on GPU")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU inside each pass (Ultralytics val uses 0.7)")
    ap.add_argument("--end2end", action="store_true", help="use YOLO26's NMS-free one-to-one head instead of NMS")
    ap.add_argument("--multi-label", choices=["auto", "on", "off"], default="auto",
                    help="multi-label NMS like `yolo val` (auto: on for --eval, off for predict)")
    ap.add_argument("--project", default="runs/yolc")
    ap.add_argument("--name", default="exp")
    # mode
    ap.add_argument("--eval", action="store_true", help="evaluate global vs cluster inference on a labelled split")
    ap.add_argument("--eval-conf", type=float, default=0.001)
    ap.add_argument("--eval-tiles", action="store_true", help="also evaluate uniform tiling at the same zoom")
    ap.add_argument("--sweep", default=None, help='e.g. "zoom=1.5,2,2.5;top_k=2,3,4" (eval only)')
    ap.add_argument("--coco-eval", default=None, metavar="JSON",
                    help="also score with pycocotools against a VisDrone COCO json (YOLC's protocol), e.g. "
                         "YOLC/annotations/VisDrone2019-DET_val_coco.json")
    # outputs
    ap.add_argument("--save-vis", action="store_true")
    ap.add_argument("--save-txt", action="store_true", help="YOLO txt: cls cx cy w h conf (normalised)")
    ap.add_argument("--save-visdrone", action="store_true", help="official VisDrone-DET result txt")
    ap.add_argument("--show-density", action="store_true", help="overlay the density grid on visualisations")
    ap.add_argument("--show-conf", action="store_true", help="draw class/conf labels")
    ap.add_argument("--verbose", action="store_true")
    # cluster config
    for k, v in asdict(d).items():
        flag = "--" + k.replace("_", "-")
        if k == "fuse":
            ap.add_argument(flag, default=v, choices=["yolc+", "yolc", "nms"])
        elif k == "ms_merge":
            ap.add_argument(flag, default=v, choices=["wbf", "nms"])
        elif isinstance(v, bool):
            ap.add_argument(flag, action="store_true", default=v)
        else:
            ap.add_argument(flag, type=type(v), default=v)
    return ap


def main():
    args = build_argparser().parse_args()
    cfg = ClusterCfg(**{k: getattr(args, k) for k in asdict(ClusterCfg()).keys()})
    multi_label = args.multi_label == "on" or (args.multi_label == "auto" and args.eval)
    det = Detector(args.weights, args.device, not args.no_half, cfg.max_det, args.iou, args.end2end, multi_label)
    cfg = cfg.resolved(det.train_imgsz)
    files = resolve_source(args.source, args.data)
    print(f"Model: {args.weights} | classes: {len(det.names)} | train imgsz: {det.train_imgsz} | "
          f"device: {det.device} half={det.half} | iou={args.iou} end2end={args.end2end} multi_label={det.multi_label} | {len(files)} file(s)")
    if args.eval:
        run_eval(det, files, cfg, args)
    else:
        run_predict(det, files, cfg, args)


if __name__ == "__main__":
    main()
