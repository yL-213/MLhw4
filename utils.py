import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from typing import List


def pixel_to_image(pixel_color: List[int], colormap: List[List[int]]) -> Image.Image:
    while len(pixel_color) < 400:
        pixel_color.append(0)
    pixel_data = [colormap[pixel] for pixel in pixel_color]
    image_array = np.array(pixel_data, dtype=np.uint8).reshape(20, 20, 3)
    return Image.fromarray(image_array)


def show_images(images: List[Image.Image]) -> None:
    num_images = min(96, len(images))
    fig, axes = plt.subplots(6, 16, figsize=(16, 6))
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        if i < num_images:
            ax.imshow(images[i])
            ax.axis('off')
        else:
            ax.axis('off')
    plt.tight_layout()
    plt.show()