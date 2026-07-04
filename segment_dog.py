import cv2
import numpy as np

from inference.models import YOLOWorld
from segment_anything import sam_model_registry, SamPredictor

IMAGE_PATH = "/home/stud2/openstory_demo/dog/story_frames/frame_0100.jpg"
SAM_CHECKPOINT = "/home/stud2/models/sam/sam_vit_b_01ec64.pth"

# ---------- YOLOWorld ----------
model = YOLOWorld(model_id="yolo_world/l")
model.set_classes(["dog"])

results = model.infer(IMAGE_PATH)

dog = results.predictions[0]

x1 = int(dog.x - dog.width / 2)
y1 = int(dog.y - dog.height / 2)
x2 = int(dog.x + dog.width / 2)
y2 = int(dog.y + dog.height / 2)

print("Dog box:", x1, y1, x2, y2)

# ---------- SAM ----------
image = cv2.imread(IMAGE_PATH)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
predictor = SamPredictor(sam)

predictor.set_image(image_rgb)

box = np.array([x1, y1, x2, y2])

masks, scores, logits = predictor.predict(
    box=box,
    multimask_output=False
)
mask = masks[0]

# save mask
cv2.imwrite(
    "dog_mask.png",
    (mask * 255).astype(np.uint8)
)

# segmented dog
segmented = image.copy()
segmented[~mask] = 0

cv2.imwrite(
    "segmented_dog.png",
    segmented
)

print("Saved dog_mask.png")
print("Saved segmented_dog.png")
