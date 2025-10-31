import requests
from PIL import Image, ImageDraw
import io


HF_TOKEN = input("").strip()
API_URL = "https://api-inference.huggingface.co/models/facebook/detr-resnet-50"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}


image_path = ""  
with open(image_path, "rb") as f:
    image_bytes = f.read()


print("⏳ Sending image to Hugging Face model for object detection...")
response = requests.post(API_URL, headers=headers, data=image_bytes)

if response.status_code != 200:
    print("❌ Error:", response.status_code, response.text)
    exit()

results = response.json()


image = Image.open(io.BytesIO(image_bytes))
draw = ImageDraw.Draw(image)

emoji_map = {
    "person": "🧍",
    "car": "🚗",
    "dog": "🐶",
    "cat": "🐱",
    "bicycle": "🚲",
    "bird": "🐦",
}

for obj in results:
    label = obj["label"]
    score = obj["score"]
    box = obj["box"]
    if score < 0.8:
        continue

    x1, y1, x2, y2 = box["xmin"], box["ymin"], box["xmax"], box["ymax"]
    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

    emoji = emoji_map.get(label, "📦")
    text = f"{emoji} {label} ({score:.2f})"
    draw.text((x1 + 5, y1 + 5), text, fill="white")


output_path = "detected_output.jpg"
image.save(output_path)
image.show()

print(f"✅ Done! Saved as {output_path}")
