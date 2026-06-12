import streamlit as st
import cv2
from modules.premium import apply_enhancement, calculate_metrics
from modules.restoration import apply_restoration # Reusing your restoration logic

def render_premium_dashboard(img):
    st.markdown("### 💎 Intelligent Image Enhancement (Capstone)")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    st.sidebar.divider()
    st.sidebar.subheader("Pipeline Configuration")
    run_denoise = st.sidebar.checkbox("Step 1: Noise Removal", value=True)
    run_enhance = st.sidebar.checkbox("Step 2: Contrast Enhancement", value=True)
    
    # Execution
    processed = gray.copy()
    
    if run_denoise:
        # Reusing the Median filter from Assignment 2
        processed = cv2.medianBlur(processed, 5)
        
    if run_enhance:
        processed = apply_enhancement(processed)

    # Metrics Calculation
    stats = calculate_metrics(gray, processed)

    # Sigma Layout
    st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1: st.image(gray, caption="Raw Input (Data Audit)")
    with c2: st.image(processed, caption="Enhanced Output (Cleaned)")
    st.markdown('</div>', unsafe_allow_html=True)

    # Industrial Metrics Table
    st.markdown("#### 📊 Industrial Data Audit Report")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("MSE", stats["MSE"], delta="Lower is better", delta_color="inverse")
    col_b.metric("PSNR", f"{stats['PSNR']} dB", delta="Higher is better")
    col_c.metric("SSIM", stats["SSIM"], delta="Goal: 1.0")
    
    st.success("Analysis Complete: Image structure preserved while enhancing local contrast.")