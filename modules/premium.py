import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('image.jpg', 0)

# Get min and max
r_min = np.min(img)
r_max = np.max(img)

# Apply contrast stretching
stretched = ((img - r_min) / (r_max - r_min)) * 255
stretched = stretched.astype('uint8')

# Display
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(img, cmap='gray')

plt.subplot(1,2,2)
plt.title("Contrast Stretched")
plt.imshow(stretched, cmap='gray')

plt.show()