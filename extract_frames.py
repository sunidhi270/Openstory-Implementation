import cv2
import os

video_path = "My Dog Has The Best Beach Day [62RlHeamGDA].mp4"
output_dir = os.path.expanduser("~/openstory_demo/dog/frames")

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
frame_interval = int(fps * 2)  # one frame every 2 seconds

count = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if count % frame_interval == 0:
        cv2.imwrite(
            os.path.join(output_dir, f"frame_{saved:04d}.jpg"),
            frame
        )
        saved += 1

    count += 1

cap.release()

print(f"Saved {saved} frames")
