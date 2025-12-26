import os
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = "data/images"

print("📁 data/images içeriği:")
print(os.listdir(BASE_DIR))

for root, dirs, files in os.walk(BASE_DIR):
    if len(files) > 0:
        print(f"\n📂 {root}")
        for img_name in files[:3]:
            img_path = os.path.join(root, img_name)
            img = Image.open(img_path)

            plt.imshow(img)
            plt.title(root)
            plt.axis("off")
            plt.show()
