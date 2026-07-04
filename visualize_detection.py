from inference.models import YOLOWorld
import cv2

IMAGE_PATH = "/home/stud2/openstory_demo/dog/story_frames/frame_0100.jpg"

model = YOLOWorld(model_id="yolo_world/l")
model.set_classes(["dog", "person"])

results = model.infer(IMAGE_PATH)

img = cv2.imread(IMAGE_PATH)

for pred in results.predictions:
    x = int(pred.x - pred.width / 2)
    y = int(pred.y - pred.height / 2)
    w = int(pred.width)
    h = int(pred.height)

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        f"{pred.class_name} {pred.confidence:.2f}",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

cv2.imwrite("detected_frame.jpg", img)

print("Saved detected_frame.jpg")
