import streamlit as st
import cv2
import numpy as np
from modules.capture import apply_face_enhancement
from modules.premium import calculate_metrics # Reusing your metrics logic

def render_capture_dashboard():
    # Initialize session state
    if 'capture_status' not in st.session_state:
        st.session_state.capture_status = 'waiting' 
    if 'captured_frame' not in st.session_state:
        st.session_state.captured_frame = None

    # --- STAGE: STREAMING ---
    if st.session_state.capture_status == 'streaming':
        st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
        col1, col2 = st.columns([3, 1])
        
        with col2:
            st.markdown("#### ⚡ Live Feed")
            if st.button("📸 TAKE SHOT", use_container_width=True, type="primary"):
                st.session_state.capture_status = 'success'
                st.rerun()
            if st.button("❌ EXIT", use_container_width=True):
                st.session_state.capture_status = 'waiting'
                st.rerun()

        with col1:
            placeholder = st.empty()
            cap = cv2.VideoCapture(0)
            while st.session_state.capture_status == 'streaming':
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                st.session_state.captured_frame = frame
                placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)
            cap.release()
        st.markdown('</div>', unsafe_allow_html=True)

    # --- STAGE: PREMIUM ENHANCEMENT & AUDIT ---
    elif st.session_state.capture_status == 'success':
        st.markdown('<h2 style="color: #2dd4bf;">💎 Premium Acquisition Report</h2>', unsafe_allow_html=True)
        
        raw_img = st.session_state.captured_frame
        
        # Sidebar Controls for Post-Processing
        st.sidebar.divider()
        st.sidebar.subheader("Neural Engine Tuning")
        mode = st.sidebar.selectbox("Enhancement Protocol", 
                                    ["Original", "Detail Sharpener", "Low-Light Boost", "Cyber Edge"])
        
        # Process Image
        enhanced_img = apply_face_enhancement(raw_img, mode)
        
        # Calculate Premium Metrics (Audit)
        # We convert to gray for standardized SSIM/PSNR calculation
        gray_raw = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
        gray_enhanced = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
        stats = calculate_metrics(gray_raw, gray_enhanced)

        # UI Layout: Side-by-Side Comparison
        st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.image(raw_img, channels="BGR", caption="Source Data (Raw)")
        with c2:
            st.image(enhanced_img, channels="BGR", caption=f"Enhanced Output ({mode})")
        st.markdown('</div>', unsafe_allow_html=True)

        # Premium Audit Metrics (The "Sigma" Feature)
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Structural Integrity (SSIM)", stats["SSIM"], delta="Goal: 1.0")
        m2.metric("Signal Fidelity (PSNR)", f"{stats['PSNR']} dB")
        m3.metric("Error Variance (MSE)", stats["MSE"], delta="Lower is better", delta_color="inverse")
        
        if st.button("♻️ DISCARD & RETAKE"):
            st.session_state.capture_status = 'streaming'
            st.rerun()

    else:
        # Default state: Show the "Allow" prompt handled by main.py
        st.session_state.capture_status = 'streaming'
        st.rerun()