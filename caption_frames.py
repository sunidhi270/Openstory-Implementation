import os

import json
from PIL import Image
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration

MODEL_NAME = "Salesforce/blip2-opt-2.7b"

processor = Blip2Processor.from_pretrained(MODEL_NAME,use_fast=False)

model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16
).to("cuda")

frame_dir = os.path.expanduser("~/openstory_demo/dog/story_frames")

results = []

files = sorted(
    [f for f in os.listdir(frame_dir) if f.endswith(".jpg")]
)

for i, fname in enumerate(files):
    path = os.path.join(frame_dir, fname)

    image = Image.open(path).convert("RGB")

    inputs = processor(
        image,
        return_tensors="pt"
    ).to("cuda", torch.float16)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=30
    )

caption = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0].strip()

    print(f"[{i+1}/{len(files)}] {fname}: {caption}")

    results.append({
        "frame": fname,
        "caption": caption
    })

with open("dog_captions.json", "w") as f:
    json.dump(results, f, indent=2)

print("Saved dog_captions.json")
