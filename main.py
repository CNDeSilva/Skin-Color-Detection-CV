import cv2
import numpy as np
import matplotlib.pyplot as plt

# 
def calculate_chromaticity(image):
    """
    Convert an image from RGB to xy chromaticity space.
    Chromaticity normalizes color values by dividing by the sum of all color channels.
    """
    img = image.astype(np.float32)

    sum_rgb = np.sum(img, axis=2, keepdims=True)
    sum_rgb[sum_rgb == 0] = 1  # Avoid division by zero

    x = img[:, :, 0] / sum_rgb[:, :, 0]
    y = img[:, :, 1] / sum_rgb[:, :, 0]

    # Visualize chromaticity maps and distribution
    visualize_chromaticity(image, x, y)
    return x, y

def visualize_chromaticity(image, x, y):
    """ Visualizes chromaticity maps and distribution. """
    plt.figure(figsize=(15, 8))

    # Original image
    plt.subplot(221)
    plt.imshow(image)
    plt.title("Segmented Image")
    plt.axis("off")

    # x Chromaticity
    plt.subplot(222)
    plt.imshow(x, cmap="jet")
    plt.title("x Chromaticity")
    plt.colorbar()
    plt.axis("off")

    # y Chromaticity
    plt.subplot(223)
    plt.imshow(y, cmap="jet")
    plt.title("y Chromaticity")
    plt.colorbar()
    plt.axis("off")

    # Chromaticity distribution
    plt.subplot(224)
    mask = np.random.random(x.shape[:2]) < 0.01
    plt.scatter(x[mask], y[mask], alpha=0.1, s=1)
    plt.xlabel("x Chromaticity")
    plt.ylabel("y Chromaticity")
    plt.title("Chromaticity Distribution")
    plt.grid(True)
    plt.axis([0, 1, 0, 1])

    plt.tight_layout()
    plt.show()

def mean_shift_algorithm(image):
    """
    Apply Mean-Shift segmentation to group pixels with similar color values.
    This step reduces noise and improves skin detection.
    """
    # Convert to LAB color space for better segmentation
    image_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    # Apply Mean-Shift filtering
    segmented = cv2.pyrMeanShiftFiltering(image_lab, 20, 40)

    # Convert back to RGB
    segmented_rgb = cv2.cvtColor(segmented, cv2.COLOR_LAB2RGB)

    # Show original and segmented images side by side
    combined_img = np.hstack((image, segmented))
    
    # Show the combined image
    cv2.imshow("Original (Left) vs Segmented (Right)", cv2.cvtColor(combined_img, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return segmented_rgb, segmented  # Return both versions


def skin_color_detector(image):
    """ Detect skin regions using chromaticity after Mean-Shift segmentation. """
    
    # Apply Mean-Shift to segment the image
    segmented_rgb, segmented = mean_shift_algorithm(image)

    # Compute chromaticity
    x, y = calculate_chromaticity(segmented)

    # Define skin color thresholds
    skin_mask = (x > 0.3) & (x < 0.6) & (y > 0.2) & (y < 0.5)

    # Apply mask to the segmented image
    output = segmented_rgb.copy()
    output[~skin_mask] = np.array([255, 255, 255], dtype=np.uint8)  # Set non-skin pixels to white

    # Show original and final result side by side
    combined_result = np.hstack((img_rgb, output))
    cv2.imshow("Original (Left) vs Skin Detection (Right)", cv2.cvtColor(combined_result, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()



# Main function
if __name__ == "__main__":
    # Read the image
    img = cv2.imread('images/af01.jpg')
    if img is None:
        raise ValueError("Error: Could not load image. Please check if the file exists and the path is correct.")
    
    # Convert BGR to RGB (OpenCV uses BGR by default)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Apply skin color detection
    skin_color_detector(img_rgb)
