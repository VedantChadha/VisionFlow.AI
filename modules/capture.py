import cv2
import numpy as np

def apply_face_enhancement(img, mode):
    """
    Applies selected CV filters to the captured hardware frame.
    """
    if mode == "Detail Sharpener":
        # Unsharp masking: Adding weighted version of blurred image
        gaussian_3 = cv2.GaussianBlur(img, (0, 0), 2.0)
        return cv2.addWeighted(img, 1.5, gaussian_3, -0.5, 0)
    
    elif mode == "Low-Light Boost":
        # Local Contrast Enhancement via CLAHE
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge((l,a,b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
    elif mode == "Cyber Edge":
        # Multi-stage Edge detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    return img