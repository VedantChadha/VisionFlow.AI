import streamlit as st
import cv2
from modules.scanner import apply_sampling, apply_quantization

def render_doc_scanner(img):
    # Grayscale Acquisition (Task 2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (512, 512))

    st.markdown("### 📄 Document Intelligence Engine")
    
    # Sidebar Controls specifically for this dashboard
    st.sidebar.divider()
    st.sidebar.subheader("Scanner Tuning")
    s_val = st.sidebar.select_slider("Sampling Factor", options=[1, 2, 4])
    q_val = st.sidebar.select_slider("Quantization Bits", options=[8, 4, 2])

    # Run Backend (Hard-coded logic)
    sampled = apply_sampling(gray, s_val)
    quantized = apply_quantization(gray, q_val)

    # UI Display
    st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: st.image(gray, caption="8-bit Grayscale")
    with c2: st.image(sampled, caption=f"Sampled {512//s_val}px")
    with c3: st.image(quantized, caption=f"{q_val}-bit Quantized")
    st.markdown('</div>', unsafe_allow_html=True)