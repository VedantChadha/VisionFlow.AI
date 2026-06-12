import streamlit as st
import cv2
import numpy as np
from modules.traffic import apply_edge_detection, extract_contours, apply_orb_features

def render_traffic_scanner(img):
    st.markdown("### 🚦 Intelligent Traffic Monitoring System")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    st.sidebar.divider()
    st.sidebar.subheader("Detection Mode")
    mode = st.sidebar.selectbox("Analysis Layer", ["Edge & Contour Detection", "ORB Feature Extraction"])

    if mode == "Edge & Contour Detection":
        method = st.sidebar.radio("Edge Operator", ["Canny", "Sobel"])
        edges = apply_edge_detection(gray, method)
        obj_data = extract_contours(edges)
        
        # Draw bounding boxes on a copy of the original image
        res_img = img.copy()
        for obj in obj_data:
            x, y, w, h = obj['bbox']
            cv2.rectangle(res_img, (x, y), (x+w, y+h), (45, 212, 191), 2)

        st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1: st.image(edges, caption=f"{method} Edge Map")
        with c2: st.image(res_img, caption="Object Tracking (Contours)")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.write(f"**Objects Detected:** {len(obj_data)}")

    else:
        feature_img, count = apply_orb_features(gray)
        st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
        st.image(feature_img, caption=f"ORB Keypoints Detected: {count}")
        st.markdown('</div>', unsafe_allow_html=True)
        st.info("ORB (Oriented FAST and Rotated BRIEF) is used here to identify unique points that can be tracked across frames.")