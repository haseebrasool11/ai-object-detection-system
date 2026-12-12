"""
AI Object Detection System - tasveer par
YOLO pretrained model se objects detect, classify, bounding box aur count.
"""
import sys
from collections import Counter
import cv2
from ultralytics import YOLO

# Pretrained model load karein (pehli dafa download hoga, takreeban 6 MB)
model = YOLO("yolo11n.pt")

# Tasveer ka path command se lein, warna sample tasveer
image_path = sys.argv[1] if len(sys.argv) > 1 else "bus.jpg"
image = cv2.imread(image_path)
if image is None:
    print(f"Tasveer nahi mili: {image_path}")
    sys.exit(1)

# Detection chalayein
results = model(image, verbose=False)[0]

counts = Counter()
for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    confidence = float(box.conf[0])
    class_id = int(box.cls[0])
    label = model.names[class_id]
    counts[label] += 1

    # Bounding box aur label banayein
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    text = f"{label} {confidence:.2f}"
    cv2.putText(image, text, (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    print(f"{label}: confidence {confidence:.2f}, box ({x1},{y1})-({x2},{y2})")

cv2.imwrite("detected.jpg", image)
print("\nObject counts:")
for label, count in counts.most_common():
    print(f"  {label}: {count}")
print(f"\nTotal objects: {sum(counts.values())}")
print("Result tasveer save ho gayi: detected.jpg")
