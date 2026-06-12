import cv2
import numpy as np

def apply_edge_detection(image, method="Canny", low_thr=50, high_thr=150):
    """Task 1: Detects boundaries using Sobel or Canny."""
    if method == "Sobel":
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        return cv2.convertScaleAbs(cv2.magnitude(grad_x, grad_y))
    else:
        return cv2.Canny(image, low_thr, high_thr)

def extract_contours(image):
    """Task 2: Finds object boundaries and calculates metrics."""
    # We use the edge-detected image for contour finding
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    results = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 100: # Filter small noise
            peri = cv2.arcLength(cnt, True)
            x, y, w, h = cv2.boundingRect(cnt)
            results.append({
                "bbox": (x, y, w, h),
                "area": area,
                "perimeter": peri
            })
    return results

def apply_orb_features(image):
    """Task 3: Feature Extraction using ORB."""
    orb = cv2.ORB_create(nfeatures=500)
    keypoints, descriptors = orb.detectAndCompute(image, None)
    # Draw keypoints back on a color version of the image for visualization
    output_img = cv2.drawKeypoints(image, keypoints, None, color=(0, 255, 0))
    return output_img, len(keypoints)