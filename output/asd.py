from PIL import Image
import numpy as np

img = Image.open('heightmap_cpu_20x20.ppm')
arr = np.array(img)[:,:,0].astype(float)
normalized = ((arr - arr.min()) / (arr.max() - arr.min()) * 255).astype(np.uint8)
Image.fromarray(normalized).save('heightmap_normalized.png')
