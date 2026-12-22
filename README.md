# VisdroneClustering

# Cluster-Aware and Multi-Scale Inference for Tiny-Object Detection in Drone Imagery

A retraining-free adaptation of [YOLC (You Only Look Clusters)](https://github.com/dawn-ech/YOLC) to the YOLO26 detector, evaluated on VisDrone2019-DET.

[Project report (PDF)](YOLC%20YOLO26%20VisDrone%20Project%20Report%20v4.pdf) · [Presentation (PDF)](Drone%20View%20Tiny%20Object%20Detection%20-%20presentation.pdf)

## Overview

Objects in drone images are often only a few pixels wide and gather in small crowded areas. YOLC handles this by zooming into crowded areas, but it finds them with a heatmap from a specially trained network. YOLO26 has no such heatmap.

This project finds the crowded areas from the detector's own first-pass boxes instead. The trained detector's weights are not changed during inference.

**Main contributions**

- **Heatmap-free cluster search.** First-pass boxes are turned into a density map that gives tiny objects more weight.
- **Size-aware fusion.** Crop results replace full-image results inside a crop, but large objects keep their full-image box.
- **A corrected baseline.** Matching the padding and label settings of the Ultralytics validator raised the measured baseline from 0.339 to 0.365 mAP50-95.
- **A controlled comparison** of clustering, multi-scale testing and both together, including a negative result: the two do not add up.

## Results

VisDrone2019-DET validation set (548 images, 10 classes), YOLC evaluation protocol, values in %.

| Method | AP | AP50 | AP75 | AP small | AP medium | AP large | ms / image |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLC, full image | 35.5 | 59.3 | 35.9 | 26.9 | 47.8 | 59.4 | 179 |
| YOLC, k = 2 | 37.8 | 61.7 | 39.4 | 30.5 | 48.3 | 55.4 | 537 |
| YOLC, k = 2, multi-scale | 39.6 | 63.7 | 41.6 | **32.8** | 49.4 | 56.7 | 537 |
| Ours, full image | 37.0 | 59.9 | 38.2 | 27.8 | 49.8 | **64.9** | 15 |
| Ours, clustering | 39.6 | 63.4 | 41.5 | 31.5 | 51.0 | 64.7 | 48 |
| Ours, 3 scales | 40.0 | 64.0 | 41.8 | 31.8 | 51.6 | 62.0 | 74 |
| **Ours, 3 scales + flip** | **41.0** | **65.2** | **43.2** | 32.7 | **52.6** | 62.8 | 150 |

**How to read this table**

- YOLC values come from its paper. Its times were measured on an RTX 2080 Ti and ours on an RTX 5070 Ti, so the times are not directly comparable.
- Our detector starts 1.5 points above YOLC's, so part of the final margin comes from the detector and not from the method. Clustering adds 2.6 points here, and 2.3 points for YOLC with k = 2.
- Combining crops with multi-scale testing did not help: the best result was 39.7 with crops and 41.0 without.

## Method

1. **Global pass.** YOLO26l runs on the full image. Low-confidence boxes are kept as clues.
2. **Density map.** Each box adds a weight of `min(1, 32 / sqrt(w * h))` to a grid with 16 cells along the long side.
3. **Clusters.** Cells with at least 25% of the highest cell weight are joined with their neighbours. The three heaviest clusters are kept.
4. **Crop windows.** Each cluster is enlarged by 1.2 times and processed at 1.5 times zoom. Very large clusters are split into tiles.
5. **Crop passes.** The same detector runs on every crop.
6. **Fusion.** Boxes cut by a crop edge are dropped, objects of 48 px or more keep their full-image box, and non-maximum suppression removes duplicates.

**Multi-scale testing** is a separate option. The full image is tested at 1.0, 1.25 and 1.5 times the base size, with and without a horizontal flip, and the boxes are merged with Weighted Box Fusion.

## Repository structure

| File | Description |
|---|---|
| `Clustering.py` | Clustering with size-aware fusion: one image size, up to three zoomed clusters |
| `Multiscale.py` | Multi-scale testing at three image sizes, without crops |
| `MultiScale+Flip.py` | Multi-scale testing at three image sizes, each also mirrored, without crops (best result) |
| `Train_yolo.py` | Trains YOLO26 on VisDrone with DINOv3 feature distillation |
| `YOLC YOLO26 VisDrone Project Report v4.pdf` | Full project report |
| `Drone View Tiny Object Detection - presentation.pdf` | Presentation slides |

## Installation

```bash
git clone https://github.com/KarthikSwamy129/VisdroneClustering.git
cd VisdroneClustering
pip install torch torchvision ultralytics opencv-python numpy pyyaml pycocotools
```

The reported results used Python 3.12, PyTorch 2.14.1 and Ultralytics 8.4.250 on an NVIDIA RTX 5070 Ti (16 GB) with half precision.

## Data and weights

1. Download [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) and convert the labels to YOLO format.
2. Create a dataset file, for example `visdrone.yaml`:

   ```yaml
   path: /path/to/VisDrone_YOLO
   train: images/train
   val: images/val
   test: images/test
   names:
     0: pedestrian
     1: people
     2: bicycle
     3: car
     4: van
     5: truck
     6: tricycle
     7: awning-tricycle
     8: bus
     9: motor
   ```

3. For the YOLC evaluation protocol, get `VisDrone2019-DET_val_coco.json` from the [YOLC repository](https://github.com/dawn-ech/YOLC).

Trained weights and the dataset are not included in this repository. The scripts contain default paths from the original machine, so always pass `--weights` and `--data`.

## Usage

The three inference scripts share the same code and options. They differ only in their default settings.

**Evaluate on the validation set**

```bash
# Clustering (AP 39.6)
python Clustering.py --eval --weights best.pt --data visdrone.yaml --coco-eval VisDrone2019-DET_val_coco.json

# 3 scales (AP 40.0)
python Multiscale.py --eval --weights best.pt --data visdrone.yaml --coco-eval VisDrone2019-DET_val_coco.json

# 3 scales + flip (AP 41.0)
python "MultiScale+Flip.py" --eval --weights best.pt --data visdrone.yaml --coco-eval VisDrone2019-DET_val_coco.json
```

The `global` row in the output is the plain full-image baseline. For clustering, read the cluster row. For the multi-scale scripts, read the `global[ms ...]` row.

**Run on your own images or video**

```bash
python Clustering.py --source path/to/images --weights best.pt --save-vis --save-txt
python Clustering.py --source drone.mp4 --weights best.pt
```

Results are saved in `runs/yolc/`. Add `--show-density` to draw the density grid.

**Main options**

| Option | `Clustering.py` | `Multiscale.py` | `MultiScale+Flip.py` | Meaning |
|---|---|---|---|---|
| `--scales` | 1 | 1,1.25,1.5 | 1,1.25,1.5 | Image sizes relative to the base size |
| `--flip` | off | off | on | Adds a mirrored pass for each size |
| `--top-k` | 3 | 0 | 0 | Maximum number of clusters per image; 0 turns crops off |
| `--zoom` | 1.5 | 1.5 | 1.5 | Crop zoom relative to the full-image pass |
| `--keep-large` | 48 | 48 | 48 | Objects at least this many pixels in size keep their full-image box |
| `--conf` | 0.25 | 0.25 | 0.25 | Confidence threshold for saved detections |

To combine multi-scale testing with clustering, add `--top-k 3` to either multi-scale script.

Run `python Clustering.py --help` for the full list.

## Training (optional)

Training is not part of the inference method. `Train_yolo.py` was used to prepare the detector: a frozen DINOv3 teacher guides the YOLO26 features during training and is removed from the saved weights.

It needs a local copy of the [DINOv3 repository](https://github.com/facebookresearch/dinov3) and its pretrained weights.

```bash
python Train_yolo.py --model yolo26l.pt --data visdrone.yaml --dinov3-repo path/to/dinov3 --dinov3-arch dinov3_vitl16 --dinov3-weights path/to/dinov3_vitl16_weights.pth --imgsz 1024 --batch 6 --epochs 200
```

## Limitations

- Settings were chosen and scored on the same validation images.
- Only one dataset and one detector were tested, and each setting was run once.
- Timing comparisons with YOLC mix the effect of the method with that of the hardware.

## References

- C. Liu, G. Gao, Z. Huang, Z. Hu, Q. Liu, and Y. Wang, "YOLC: You Only Look Clusters for Tiny Object Detection in Aerial Images," *IEEE Transactions on Intelligent Transportation Systems*, vol. 25, no. 10, pp. 13863–13875, 2024. [Code](https://github.com/dawn-ech/YOLC)
- G. Jocher et al., "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models," arXiv:2606.03748, 2026. [Code](https://github.com/ultralytics/ultralytics)
- [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset)
- [DINOv3](https://github.com/facebookresearch/dinov3)

## Author

**Karthik Mahesh Swamy** (1146080)
Department of Computer Science and Engineering, Yuan Ze University
Course: Data Science (1151_CS531_A)
