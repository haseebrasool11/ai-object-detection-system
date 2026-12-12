# AI Object Detection System

A computer vision project by **Haseeb Rasool** — BS Robotics & AI student at the University of Lahore.

## What it does

- Detects objects from a camera or an image
- Classifies each object (person, car, chair, bottle, and 80 classes in total)
- Draws bounding boxes with labels and confidence scores
- Counts objects by class and shows the total

## Tech stack

- Python
- OpenCV — camera and image handling, drawing boxes
- YOLO (YOLO11n pretrained model) — object detection
- PyTorch — the deep learning framework YOLO runs on

Cost: free, using pretrained models.

## Run on an image

```bash
pip install -r requirements.txt
python detect_image.py bus.jpg
```

The result is saved as `detected.jpg`, and object counts are printed in the terminal.

## Run live camera

```bash
python detect_camera.py
```

Press `q` to quit.
