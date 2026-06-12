import cv2
import numpy as np
import random

def add_gaussian_noise(image, sigma=25):
    """Simulates sensor noise using a normal distribution."""
    row, col = image.shape
    mean = 0
    gauss = np.random.normal(mean, sigma, (row, col))
    noisy = image + gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

def add_sp_noise(image, amount=0.02):
    """Simulates transmission errors (Salt & Pepper)."""
    output = np.copy(image)
    # Salt noise
    num_salt = np.ceil(amount * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in image.shape]
    output[tuple(coords)] = 255
    # Pepper noise
    num_pepper = np.ceil(amount * image.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in image.shape]
    output[tuple(coords)] = 0
    return output

def apply_restoration(image, filter_type, kernel_size=3):
    """Restores the image based on selected classical filters."""
    if filter_type == "Mean (Blur)":
        return cv2.blur(image, (kernel_size, kernel_size))
    elif filter_type == "Median":
        return cv2.medianBlur(image, kernel_size)
    elif filter_type == "Gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    return image