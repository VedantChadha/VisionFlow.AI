import cv2
import numpy as np

def apply_sampling(image, scale_factor):
    """
    Task 3: Image Sampling (Resolution Analysis)
    Down-samples by skipping pixels, then up-samples to show pixelation.
    """
    # Hard-coded sampling using NumPy slicing [start:stop:step]
    # If factor is 4, we take every 4th pixel, reducing 512 to 128
    sampled_img = image[::scale_factor, ::scale_factor]
    
    # Scale back to original size for visual comparison using Nearest Neighbor
    h, w = image.shape[:2]
    return cv2.resize(sampled_img, (w, h), interpolation=cv2.INTER_NEAREST)

def apply_quantization(image, bits):
    """
    Task 4: Image Quantization (Gray Level Reduction)
    Reduces the number of intensity levels from 256 to 2^bits.
    """
    levels = 2**bits
    # Calculate the size of each bin (e.g., for 4 levels, bins are 64 units wide)
    interval = 256 // levels
    
    # Quantize: map every pixel to the start of its bin
    quantized = (image // interval) * interval
    
    return quantized.astype(np.uint8)