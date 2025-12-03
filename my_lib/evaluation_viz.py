import os
import random

import matplotlib.pyplot as plt
from PIL import Image

def display_random_images(path="./data/training"):
    folder = os.listdir(path)

    for f in folder:
        files = os.listdir(os.path.join(path, f))
        images = random.sample(files, 3)  # prendi 3 immagini a caso

        plt.figure(figsize=(10, 10))
        print(f)
        for i, filename in enumerate(images):
            img = Image.open(os.path.join(path, f, filename))
            plt.subplot(3, 3, i + 1)
            plt.imshow(img)
            plt.title(filename)
            plt.axis("off")
        plt.show()
