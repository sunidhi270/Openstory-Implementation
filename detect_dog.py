from inference.models import YOLOWorld
import cv2

IMAGE_PATH = "/home/stud2/openstory_demo/dog/story_frames/frame_0100.jpg"

model = YOLOWorld(model_id="yolo_world/l")

classes = ["dog", "person", "surfboard", "ball"]

model.set_classes(classes)

results = model.infer(IMAGE_PATH)

print(results)
