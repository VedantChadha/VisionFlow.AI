import cv2
import numpy as np

def apply_rle_compression(image):
    """
    Task 1: Lossless Compression (RLE)
    Manually counts consecutive pixel intensities.
    """
    flat = image.flatten()
    if len(flat) == 0: return [], 0
    
    encoded = []
    prev_pixel = flat[0]
    count = 0
    
    for pixel in flat:
        if pixel == prev_pixel:
            count += 1
        else:
            encoded.append((prev_pixel, count))
            prev_pixel = pixel
            count = 1
    encoded.append((prev_pixel, count))
    
    # Calculate compression ratio
    original_size = image.size
    compressed_size = len(encoded) * 2 # Storing (value, count) pairs
    ratio = original_size / compressed_size
    
    return encoded, ratio

def apply_otsu_segmentation(image):
    """
    Task 2: Image Segmentation
    Uses Otsu's method to find the optimal threshold for medical ROI.
    """
    _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

def apply_morphology(image, op_type="Opening (Remove Noise)", k_size=5):
    """
    Task 3: Morphological Refinement
    Cleans up segmented regions (removes noise, fills holes, expands or shrinks boundaries).
    """
    kernel = np.ones((k_size, k_size), np.uint8)
    
    if op_type == "Opening (Remove Noise)":
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    elif op_type == "Closing (Fill Holes)":
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    elif op_type == "Dilation (Expand Regions)":
        return cv2.dilate(image, kernel, iterations=1)
    elif op_type == "Erosion (Shrink Regions)":
        return cv2.erode(image, kernel, iterations=1)
        
    return image