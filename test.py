import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth

# Load the image
image = cv2.imread('image2.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

# Convert RGB to Chromaticity (x, y)
r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
sum_rgb = np.maximum(r + g + b, 1)  # Avoid division by zero
x = r / sum_rgb
y = g / sum_rgb

# Stack chromaticity channels into a 2D feature array
chromaticity_pixels = np.stack((x.flatten(), y.flatten()), axis=1)

# Estimate bandwidth for Mean Shift
bandwidth = estimate_bandwidth(chromaticity_pixels, quantile=0.1, n_samples=500)

# Apply Mean Shift clustering
ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
ms.fit(chromaticity_pixels)

# Get cluster centers and labels
labels = ms.labels_
cluster_centers = ms.cluster_centers_

# Reconstruct segmented image
segmented_image = np.zeros_like(image)
for i, (cx, cy) in enumerate(cluster_centers):
    # Convert chromaticity (x, y) back to RGB approximation
    r_new = (cx * 255).astype(np.uint8)
    g_new = (cy * 255).astype(np.uint8)
    b_new = ((1 - cx - cy) * 255).astype(np.uint8)
    segmented_image[labels.reshape(image.shape[:2]) == i] = [r_new, g_new, b_new]

# Display Original and Segmented Images
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(image)
ax[0].set_title("Original Image")
ax[0].axis("off")

ax[1].imshow(segmented_image)
ax[1].set_title("Segmented Image (Mean-Shift on Chromaticity)")
ax[1].axis("off")

plt.show()
