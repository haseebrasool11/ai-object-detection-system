# Object detection practice - live camera par
# camera se objects dhundta hai aur screen par box + count dikhata hai
# band karne ke liye q dabao
from collections import Counter
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# laptop ka camera kholo (0 matlab pehla camera)
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Camera nahi khula. Check karein camera laga hai ya nahi.")
    raise SystemExit

print("Camera chal raha hai. Band karne ke liye 'q' dabayein.")

while True:
    ok, frame = camera.read()
    if not ok:
        break

    results = model(frame, verbose=False)[0]
    counts = Counter()

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        label = model.names[int(box.cls[0])]
        counts[label] += 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {confidence:.2f}",
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # count screen ke upar likh do
    summary = ", ".join(f"{k}: {v}" for k, v in counts.most_common())
    cv2.putText(frame, f"Total: {sum(counts.values())}  {summary}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Haseeb AI Object Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Camera band ho gaya.")
