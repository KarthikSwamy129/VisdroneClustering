"""
DINOv3 ViT-S+/16  ->  YOLO26 feature distillation for VisDrone (Ultralytics).

How it works
------------
* The frozen DINOv3 teacher sees exactly the same augmented batch as the student (mosaic, flips, HSV ...).
  Its last-layer patch tokens form a stride-16 feature map with 384 channels.
* The student's neck outputs that feed the Detect head (P3/P4/P5, or P2..P5 for the -p2 model) each go through
  a small projector (3x3 conv-BN-SiLU + 1x1 conv) to 384 channels.
* The teacher map is resized to each level and a cosine-distance loss is applied, with extra weight on cells
  that overlap ground-truth boxes (important for VisDrone's tiny objects).
* Projectors are training-only: they are stripped from every checkpoint, so best.pt / last.pt are plain
  YOLO26 models with zero extra inference cost (predict / val / export work exactly as usual).

Usage (Windows, from C:\\dino):
    python train_dino_kd.py --model yolo26l.pt --data C:/dino/VisDrone_YOLO/visdrone.yaml ^
        --dinov3-repo C:/dino/dinov3 ^
        --dinov3-weights C:/dino/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth ^
        --imgsz 1024 --batch 6 --epochs 200 --name y26l_dinokd

Resume:
    python train_dino_kd.py --resume runs/detect/y26l_dinokd/weights/last.pt --dinov3-repo ... --dinov3-weights ...
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model

# --------------------------------------------------------------------------------------------------------------
# Global KD state. The teacher is deliberately NOT a submodule of the YOLO model, so it is never optimised,
# never copied into the EMA and never pickled into a checkpoint.
# --------------------------------------------------------------------------------------------------------------
KD: dict = {
    "repo": None,
    "weights": None,
    "arch": "dinov3_vits16plus",
    "teacher": None,
    "dim": 384,
    "layers": [-1],  # DINOv3 block indices (-1 = last); 1 value = shared by all levels, else one per level
    "scale": 1.0,  # teacher input = student input * scale (rounded to a multiple of 16)
    "weight": 1.0,  # KD loss weight
    "fg_weight": 2.0,  # extra weight on cells overlapping GT boxes (total fg weight = 1 + fg_weight)
    "schedule": "constant",  # constant | linear | cosine
    "off_last": 0,  # turn KD off for the last N epochs
}

# embed dim / depth of the public DINOv3 ViTs (LVD-1689M)
ARCHS = {
    "dinov3_vits16": (384, 12),
    "dinov3_vits16plus": (384, 12),
    "dinov3_vitb16": (768, 12),
    "dinov3_vitl16": (1024, 24),
    "dinov3_vith16plus": (1280, 32),
}

_MEAN = (0.485, 0.456, 0.406)  # DINOv3 LVD-1689M weights use ImageNet normalisation
_STD = (0.229, 0.224, 0.225)


def load_teacher(device: torch.device) -> nn.Module:
    """Build DINOv3 from the local repo and load the local checkpoint (no internet / torch.hub needed)."""
    repo = str(Path(KD["repo"]).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from dinov3.hub import backbones

    model = getattr(backbones, KD["arch"])(pretrained=False)
    if KD["weights"]:
        sd = torch.load(KD["weights"], map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        LOGGER.info(f"DINOv3 KD: loaded teacher {KD['arch']} from {KD['weights']}")
    else:
        LOGGER.warning("DINOv3 KD: no teacher weights given - using RANDOM teacher (smoke-test only!)")
    model.eval().requires_grad_(False).to(device)
    if model.embed_dim != KD["dim"]:
        raise ValueError(f"teacher embed_dim {model.embed_dim} != projector dim {KD['dim']}")
    return model


@torch.no_grad()
def teacher_features(img: torch.Tensor) -> list[torch.Tensor]:
    """img: (B,3,H,W) float in [0,1], RGB (Ultralytics batch['img'] after preprocess_batch)."""
    if KD["teacher"] is None:
        KD["teacher"] = load_teacher(img.device)
    t = KD["teacher"]
    H, W = img.shape[-2:]
    th = max(16, int(round(H * KD["scale"] / 16)) * 16)
    tw = max(16, int(round(W * KD["scale"] / 16)) * 16)
    x = img.float()
    if (th, tw) != (H, W):
        x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False, antialias=th < H)
    mean = x.new_tensor(_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(_STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    layers = sorted(set(KD["layers"]))
    use_cuda = x.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        feats = t.get_intermediate_layers(x, n=layers, reshape=True, norm=True)
    by_layer = {li: f.float() for li, f in zip(layers, feats)}
    return [by_layer[li] for li in KD["layers"]]


def gt_foreground_mask(batch: dict, B: int, h: int, w: int) -> torch.Tensor:
    """(B,h,w) float mask: 1 where a grid cell overlaps any GT box (boxes are normalised xywh)."""
    dev = batch["img"].device
    mask = torch.zeros(B, h * w, device=dev)
    boxes = batch.get("bboxes")
    if boxes is None or boxes.numel() == 0:
        return mask.view(B, h, w)
    boxes = boxes.to(dev).float()
    idx = batch["batch_idx"].to(dev).long()
    gx = (torch.arange(w, device=dev) + 0.5) / w
    gy = (torch.arange(h, device=dev) + 0.5) / h
    # a cell overlaps a box if |cell_center - box_center| <= box_half + cell_half
    ix = ((gx[None] - boxes[:, 0:1]).abs() <= boxes[:, 2:3] / 2 + 0.5 / w).half()  # (N,w)
    iy = ((gy[None] - boxes[:, 1:2]).abs() <= boxes[:, 3:4] / 2 + 0.5 / h).half()  # (N,h)
    for s in range(0, boxes.shape[0], 1024):  # chunk to bound memory on crowded VisDrone mosaics
        m = (iy[s : s + 1024, :, None] * ix[s : s + 1024, None, :]).flatten(1).float()  # (n, h*w)
        mask.index_add_(0, idx[s : s + 1024], m)
    return mask.clamp_(max=1.0).view(B, h, w)


def make_projector(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, 1, 1, bias=False),
        nn.BatchNorm2d(c_in),
        nn.SiLU(inplace=True),
        nn.Conv2d(c_in, c_out, 1),
    )


class DinoKDDetectionModel(DetectionModel):
    """DetectionModel + KD projectors + KD loss. Saved to disk as a plain DetectionModel."""

    def __init__(self, cfg="yolo26l.yaml", ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        head = self.model[-1]
        chans = [next(m for m in head.cv2[i].modules() if isinstance(m, nn.Conv2d)).in_channels for i in range(len(head.f))]
        n = len(chans)
        if len(KD["layers"]) not in (1, n):
            raise ValueError(f"--teacher-layers needs 1 or {n} values for this model, got {KD['layers']}")
        if len(KD["layers"]) == 1:
            KD["layers"] = KD["layers"] * n
        self.kd_proj = nn.ModuleList(make_projector(c, KD["dim"]) for c in chans)
        self.kd_scale = 1.0
        if verbose and RANK in {-1, 0}:
            LOGGER.info(f"DINOv3 KD: projectors on {n} levels, student channels {chans} -> {KD['dim']}")

    # forward that also returns the Detect-head input feature maps
    def _forward_with_feats(self, x):
        y, feats, head = [], None, self.model[-1]
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if m is head:
                feats = list(x)  # copy: some heads modify the list in place
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x, feats

    def _with_zero_kd(self, loss, items, device):
        items = dict(items)
        items["kd_loss"] = torch.zeros((), device=device)
        return torch.cat([loss.reshape(-1), torch.zeros(1, device=device)]), items

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        img = batch["img"]
        kd_on = self.training and preds is None and self.kd_scale > 0 and KD["weight"] > 0 and KD["repo"]
        if not kd_on:  # validation-during-training, or KD switched off
            if preds is None:
                preds = self.forward(img)
            loss, items = self.criterion(preds, batch)
            return self._with_zero_kd(loss, items, img.device)

        preds, feats = self._forward_with_feats(img)
        loss, items = self.criterion(preds, batch)

        t_feats = teacher_features(img)
        B = img.shape[0]
        kd = img.new_zeros(())
        for proj, s_feat, t_feat in zip(self.kd_proj, feats, t_feats):
            s = proj(s_feat).float()
            h, w = s.shape[-2:]
            if t_feat.shape[-2:] != (h, w):
                mode = "area" if t_feat.shape[-2] > h else "bilinear"
                t_feat = F.interpolate(t_feat, size=(h, w), mode=mode, **({} if mode == "area" else {"align_corners": False}))
            dist = 1.0 - F.cosine_similarity(s, t_feat, dim=1, eps=1e-6)  # (B,h,w)
            wgt = 1.0 + KD["fg_weight"] * gt_foreground_mask(batch, B, h, w) if KD["fg_weight"] > 0 else torch.ones_like(dist)
            kd = kd + (dist * wgt).sum() / wgt.sum()
        kd = kd / len(feats)

        items = dict(items)
        items["kd_loss"] = kd.detach()
        kd_total = kd * KD["weight"] * self.kd_scale * B  # *B matches Ultralytics' loss scaling
        return torch.cat([loss.reshape(-1), kd_total.reshape(1)]), items


class DinoKDTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DinoKDDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)
        return model

    def save_model(self):
        """Save the EMA as a plain DetectionModel without projectors -> clean, portable checkpoints."""
        ema = self.ema.ema
        proj = ema._modules.pop("kd_proj", None)
        cls = ema.__class__
        ema.__class__ = DetectionModel
        try:
            return super().save_model()
        finally:
            ema.__class__ = cls
            if proj is not None:
                ema._modules["kd_proj"] = proj


def kd_epoch_schedule(trainer):
    e, E = trainer.epoch, trainer.epochs
    if KD["schedule"] == "linear":
        s = 1.0 - e / E
    elif KD["schedule"] == "cosine":
        s = 0.5 * (1.0 + math.cos(math.pi * e / E))
    else:
        s = 1.0
    if KD["off_last"] and e >= E - KD["off_last"]:
        s = 0.0
    m = unwrap_model(trainer.model)
    if hasattr(m, "kd_scale"):
        m.kd_scale = s
    if e == trainer.start_epoch or s == 0.0:
        LOGGER.info(f"DINOv3 KD: epoch {e + 1}/{E} kd_scale={s:.3f}")


def parse_args():
    ap = argparse.ArgumentParser(description="DINOv3 -> YOLO26 feature distillation")
    ap.add_argument("--model", default="yolo26l.pt", help="student: .pt (pretrained) or .yaml (e.g. yolo26l-p2.yaml)")
    ap.add_argument("--pretrained", default=None, help="weights to load into a .yaml student, e.g. yolo26l.pt")
    ap.add_argument("--data", default="C:/dino/VisDrone_YOLO/visdrone.yaml")
    ap.add_argument("--dinov3-repo", default="C:/dino/dinov3")
    ap.add_argument("--dinov3-weights", default="C:/dino/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth")
    ap.add_argument("--dinov3-arch", default="dinov3_vits16plus", choices=sorted(ARCHS))
    ap.add_argument("--teacher-layers", default="-1", help="DINOv3 block index(es), -1 = last; e.g. '7,9,11' (P3,P4,P5)")
    ap.add_argument("--teacher-scale", type=float, default=1.0, help="teacher input size factor (1.5 = sharper P3 targets)")
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--kd-fg-weight", type=float, default=2.0)
    ap.add_argument("--kd-schedule", default="constant", choices=["constant", "linear", "cosine"])
    ap.add_argument("--kd-off-last", type=int, default=0, help="disable KD for the last N epochs")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default=None)
    ap.add_argument("--name", default="y26l_dinokd")
    ap.add_argument("--resume", default=None, help="path to last.pt to resume")
    ap.add_argument("--no-kd", action="store_true", help="same pipeline, KD disabled (for a fair baseline)")
    ap.add_argument("extra", nargs="*", help="extra Ultralytics args as key=value, e.g. close_mosaic=15 cache=ram")
    return ap.parse_args()


def _cast(v: str):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(v.lower(), v)


def main():
    a = parse_args()
    dim, depth = ARCHS[a.dinov3_arch]
    layers = [int(x) for x in a.teacher_layers.split(",")]
    layers = [li + depth if li < 0 else li for li in layers]
    if any(not 0 <= li < depth for li in layers):
        sys.exit(f"--teacher-layers {a.teacher_layers} out of range for {a.dinov3_arch} (depth {depth})")
    KD.update(
        dim=dim,
        repo=None if a.no_kd else a.dinov3_repo,
        weights=a.dinov3_weights or None,
        arch=a.dinov3_arch,
        layers=layers,
        scale=a.teacher_scale,
        weight=0.0 if a.no_kd else a.kd_weight,
        fg_weight=a.kd_fg_weight,
        schedule=a.kd_schedule,
        off_last=a.kd_off_last,
    )
    if KD["repo"] and not Path(KD["repo"], "dinov3", "hub", "backbones.py").exists():
        sys.exit(f"dinov3 repo not found at {KD['repo']} (git clone https://github.com/facebookresearch/dinov3)")
    if KD["weights"] and not a.no_kd and not Path(KD["weights"]).exists():
        sys.exit(f"DINOv3 weights not found: {KD['weights']}")

    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        if ck.get("optimizer") is None or ck.get("epoch", -1) < 0:
            sys.exit(f"{a.resume} is a finished (optimizer-stripped) run - nothing to resume. "
                     f"Start a new run with --model {a.resume} instead.")
        del ck
        model = YOLO(a.resume)
        model.add_callback("on_train_epoch_start", kd_epoch_schedule)
        model.train(trainer=DinoKDTrainer, resume=True)
        return

    model = YOLO(a.model)
    if a.pretrained:
        model.load(a.pretrained)
    model.add_callback("on_train_epoch_start", kd_epoch_schedule)
    train_args = dict(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        device=a.device,
        name=a.name,
        compile=False,  # the custom loss path runs eagerly
    )
    if a.project:
        train_args["project"] = a.project
    for kv in a.extra:
        k, v = kv.split("=", 1)
        train_args[k] = _cast(v)
    model.train(trainer=DinoKDTrainer, **train_args)


if __name__ == "__main__":  # required on Windows (dataloader workers re-import this file)
    main()
