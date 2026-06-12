import streamlit as st
import cv2
import numpy as np
from datetime import datetime

# Note: Keeping imports inside functions where possible for performance
# from dashboards.captureme_ui import render_capture_dashboard

# --- UI CONFIGURATION ---
st.set_page_config(page_title="VisionFlow AI", layout="wide", initial_sidebar_state="expanded")

# --- PREMIUM SIGMA GLASS CSS ---
def apply_sigma_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;700;800&display=swap');

    /* Global Transitions & Reset */
    * { font-family: 'Inter', sans-serif; transition: all 0.4s ease; }

    /* Deep Zed Black & Navy Gradient Background */
    .stApp {
        background: radial-gradient(circle at top right, #0f172a, #020617, #000000);
        color: #e2e8f0;
    }

    /* Sigma Glass Card Styling */
    div[data-testid="stVerticalBlock"] > div:has(div.sigma-card) {
        background: rgba(15, 23, 42, 0.4);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 2.5rem;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
    }

    /* Animated Border Gradient for Cards */
    .sigma-card {
        position: relative;
        overflow: hidden;
    }

    /* Custom Sidebar (Teal/Sky Blue Accent) */
    [data-testid="stSidebar"] {
        background: rgba(2, 6, 23, 0.7) !important;
        backdrop-filter: blur(25px);
        border-right: 1px solid rgba(45, 212, 191, 0.2);
    }

    /* Sigma Title: Sky Blue to Lavender Gradient */
    .sigma-title {
        font-size: 4rem !important;
        font-weight: 800;
        letter-spacing: -2px;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #2dd4bf 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        filter: drop-shadow(0 10px 10px rgba(0,0,0,0.3));
    }

    /* Floating Animation for Image/Icons */
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-15px); }
        100% { transform: translateY(0px); }
    }
    .floating-icon { animation: float 5s ease-in-out infinite; }

    /* Minimalist Info Box (Lavender Glass) */
    .stInfo {
        background: rgba(129, 140, 248, 0.1) !important;
        border: 1px solid rgba(129, 140, 248, 0.2) !important;
        color: #c7d2fe !important;
        border-radius: 15px;
    }

    /* File Uploader Sigma Glow */
    section[data-testid="stFileUploadDropzone"] {
        background: rgba(45, 212, 191, 0.03) !important;
        border: 1px dashed rgba(45, 212, 191, 0.3) !important;
        border-radius: 20px !important;
    }

    /* Metrics/Status Warning (Sky Blue Glass) */
    .stWarning {
        background: rgba(56, 189, 248, 0.05) !important;
        border: 1px solid rgba(56, 189, 248, 0.2) !important;
        color: #bae6fd !important;
    }

    /* Divider Logic */
    hr { border: 0; height: 1px; background: linear-gradient(to right, transparent, rgba(255,255,255,0.1), transparent); }
    </style>
    """, unsafe_allow_html=True)

def main():
    apply_sigma_theme()

    # --- SIDEBAR: NAVIGATION & PROFILE ---
    with st.sidebar:
        st.markdown("<h2 style='color: #2dd4bf; letter-spacing: 1px;'>NAVIGATION</h2>", unsafe_allow_html=True)
        task = st.selectbox("Intelligence Module",
                            ["Docscan", "Surveillance Restoration", "Medical Imaging System", "Traffic Monitoring", "Premium","Real-Time Capture"])
        
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        st.markdown("### 🎓 Developer")
        st.info(f"""
        **Vedant Chadha** **Roll:** 2301010235  
        **Mentor:** Dr. Atisha Dahiya  
        **Course:** Image Processing & Computer Vision
        """)
        st.caption(f"Submission: April 30, 2026")

    # --- MAIN HERO SECTION ---
    st.markdown('<h1 class="sigma-title">VisionFlow AI</h1>', unsafe_allow_html=True)
    st.markdown('<p style="font-size: 1.1rem; color: #94a3b8; font-weight: 300;">Advanced Multimodal Image Processing & Computer Vision Pipeline</p>', unsafe_allow_html=True)
    
    # Hero Glass Card
    st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
    with st.container():
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("### Core Capabilities")
            st.write("An industrial framework designed to tackle data degradation across specialized domains:")
            
            st.markdown("""
            <span style="color: #2dd4bf;">●</span> **Document** Sampling/Quantization <br>
            <span style="color: #818cf8;">●</span> **Medical** RLE/Otsu Segmentation <br>
            <span style="color: #38bdf8;">●</span> **Surveillance** Noise Restoration <br>
            <span style="color: #94a3b8;">●</span> **Traffic** Feature Analysis
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="floating-icon">', unsafe_allow_html=True)
            # FIX: Updated width handling to avoid deprecation warnings
            st.image("https://p2.piqsels.com/preview/462/910/471/lasers-eye-iris-laser.jpg", use_container_width=True)
            st.write("Precision and speed for image restoration.")
            st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # --- ACTION SECTION ---
    st.markdown("<br>", unsafe_allow_html=True)

    if task == "Real-Time Capture":
        st.markdown('<div class="sigma-card" style="text-align: center;">', unsafe_allow_html=True)
        st.write("#### 🛡️ Hardware Protocol")
        st.info("VisionFlow AI needs to synchronize with your local imaging hardware.")
        
        # UI remains identical, function triggers the same way
        if st.button("🔓 INITIATE CAMERA LINK", type="primary", use_container_width=True):
            from dashboards.captureme_ui import render_capture_dashboard
            render_capture_dashboard()
        st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        uploaded_file = st.file_uploader("Upload Image for Processing", type=['jpg', 'jpeg', 'png'])

        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            
            # Routing Logic
            if task == "Docscan":
                from dashboards.docscan_ui import render_doc_scanner
                render_doc_scanner(img)
                
            elif task == "Surveillance Restoration":
                from dashboards.surveillance import render_surveillance_scanner
                render_surveillance_scanner(img)
                
            elif task == "Medical Imaging System":
                from dashboards.medical_imaging_ui import render_medical_scanner
                render_medical_scanner(img)
                
            elif task == "Traffic Monitoring":
                from dashboards.traffic_ui import render_traffic_scanner
                render_traffic_scanner(img)
                
            elif task == "Premium":
                from dashboards.premium_ui import render_premium_dashboard
                render_premium_dashboard(img)

        else:
            st.markdown('<div class="sigma-card" style="text-align: center;">', unsafe_allow_html=True)
            st.info(f"System Ready. Please upload a source image for the {task} module.")
            st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()