import streamlit as st
import cv2
from modules.restoration import add_gaussian_noise, add_sp_noise, apply_restoration

def render_surveillance_scanner(img):
    st.markdown("### 🚔 Surveillance Restoration Engine")
    
    # Task 1: Grayscale Preprocessing
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    st.sidebar.divider()
    st.sidebar.subheader("Noise Simulation")
    noise_type = st.sidebar.radio("Select Noise Model", ["Gaussian (Sensor)", "Salt & Pepper (Signal)"])
    intensity = st.sidebar.slider("Noise Intensity", 0.0, 1.0, 0.2) if noise_type == "Salt & Pepper (Signal)" else st.sidebar.slider("Sigma (Variance)", 1, 100, 25)
    
    st.sidebar.subheader("Restoration Filter")
    f_type = st.sidebar.selectbox("Filter Type", ["Mean (Blur)", "Median", "Gaussian"])
    k_size = st.sidebar.select_slider("Kernel Size", options=[3, 5, 7, 9])

    # Generate Noisy Image
    if noise_type == "Gaussian (Sensor)":
        noisy = add_gaussian_noise(gray, intensity)
    else:
        noisy = add_sp_noise(gray, intensity)

    # Apply Restoration
    restored = apply_restoration(noisy, f_type, k_size)

    # Sigma Display
    st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: st.image(gray, caption="Original Input")
    with c2: st.image(noisy, caption=f"Noisy ({noise_type})")
    with c3: st.image(restored, caption=f"Restored ({f_type})")
    st.markdown('</div>', unsafe_allow_html=True)

    # Performance Evaluation (Assignment 2 - Task 4)
    import numpy as np
    mse = np.mean((gray - restored) ** 2)
    psnr = cv2.PSNR(gray, restored)
    
    st.subheader("📈 Performance Metrics")
    m1, m2 = st.columns(2)
    m1.metric("MSE (Lower is better)", round(mse, 2))
    m2.metric("PSNR (Higher is better)", f"{round(psnr, 2)} dB")