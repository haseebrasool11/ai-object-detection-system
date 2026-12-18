# AI Object Detection

Hi, I am Haseeb Rasool. I am a BS Robotics and Artificial Intelligence student at University of Lahore.

I made this small project to learn object detection. It was my practice to understand how a model finds objects in a picture and in live camera.

## What it does

- It detects objects from an image or from live camera
- It tells the name of object, like person, car, chair, bottle etc. Total 80 classes are there
- It draws a box around the object and writes name and confidence on it
- It also counts objects, like how many persons are in the picture

## How to run

First install the libraries:

```bash
pip install -r requirements.txt
```

For an image:

```bash
python detect_image.py bus.jpg
```

Result picture will save as `detected.jpg` and counts will print in terminal. You can also give your own picture path instead of `bus.jpg`.

For live camera:

```bash
python detect_camera.py
```

Press `q` to quit.

There is also a Colab notebook in this repo, `Object_Detection_Colab.ipynb`, if you want to try it without installing anything on your laptop.

## Live demo note

The browser live demo in `live/index.html` is a little different. That one uses COCO-SSD model in the browser, so nothing to install there. The Python version in this repo uses YOLO11n with OpenCV. Both detect same type of objects, only model is different.

## Tech I used

- Python
- OpenCV for image, camera and drawing boxes
- YOLO11n pretrained model for detection
- PyTorch, because YOLO runs on it

I did not train the model myself, I used pretrained model. It is free to use.

## What I learned

- How to load a YOLO model and run it on an image
- How bounding box coordinates work (x1, y1, x2, y2)
- How to read confidence and class name from result
- How to take live frames from camera with OpenCV and show result on screen
- Counting objects with simple Python

## Limitations

- Model only knows 80 classes, so new type of object it cannot detect
- Small objects and dark / blurry pictures sometimes miss ho jate hain
- Live camera speed depends on your laptop, slow laptop par thoda lag aa sakta hai
- This is a learning project, not a complete product
