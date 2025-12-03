# Franka Express Dataset Training Guide

## Files

* `auto_label.py` : Generates YOLO or OBB labels using **Grounding DINO** (for approximate bounding boxes) and **SAM2** (for mask segmentation).
* `prompts.yaml` : Text prompts for each class.
* `trains/` : Raw images organized by class.
* `yolo_dataset/` : Generated dataset for YOLO training (images + labels + dataset.yaml).
* `view_dataset.py` : Optional script to visualize labels.

## Sam2 
```
clone sam2
```

```
cd ~Your Path/sam2
```

```
pip install -e .
```

## Auto-Labeling

```
pip install -r requirements.txt
```

Run to generate labels:

```bash
python auto_label.py --input ./trains --output ./yolo_dataset --prompts prompts.yaml --bbox-format yolo
```

Replace `--bbox-format yolo` with `obb` for oriented boxes.

**Note:** `auto_label.py` uses Grounding DINO to detect objects roughly and SAM2 to generate precise masks for labeling.

### Viewing & Editing Auto Labelled Data

```
python view_dataset.py --data ./yolo_obb_dataset --prompts ./prompts.yaml
```

## Training YOLO

Install YOLO and train:

```bash
pip install ultralytics
```

```bash
yolo detect train data=yolo_dataset/dataset.yaml model=yolov8n.pt epochs=100 imgsz=640
```

## Notes

* `prompts.yaml` must match class names.
* YOLO: axis-aligned boxes, OBB: rotated boxes.
* Outputs: `runs/detect/train/`.
