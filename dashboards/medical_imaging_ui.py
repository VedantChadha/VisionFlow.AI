import streamlit as st
import cv2
from modules.medical import apply_rle_compression, apply_otsu_segmentation, apply_morphology

def render_medical_scanner(img):
    st.markdown("### 🏥 Medical Imaging & Diagnostic System")
    
    # Grayscale conversion for medical analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Sidebar Controls ---
    st.sidebar.divider()
    st.sidebar.subheader("Compression Logic")
    do_compress = st.sidebar.button("Run RLE Analysis")
    
    st.sidebar.subheader("Segmentation Refinement")
    # Added "Dilation (Expand Regions)" and "Erosion (Shrink Regions)" to options
    morph_op = st.sidebar.selectbox(
        "Morphological Operation", 
        [
            "None", 
            "Opening (Remove Noise)", 
            "Closing (Fill Holes)", 
            "Dilation (Expand Regions)", 
            "Erosion (Shrink Regions)"
        ]
    )
    k_val = st.sidebar.slider("Kernel Size", 3, 11, 5)

    # 1. Compression Analysis
    if do_compress:
        _, ratio = apply_rle_compression(gray)
        st.sidebar.success(f"Compression Ratio: {ratio:.2f}x")

    # 2. Segmentation Pipeline
    segmented = apply_otsu_segmentation(gray)
    
    # 3. Morphological Processing
    if morph_op != "None":
        processed = apply_morphology(segmented, morph_op, k_val)
    else:
        processed = segmented

    # Sigma Display
    st.markdown('<div class="sigma-card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: st.image(gray, caption="Original Medical Scan")
    with c2: st.image(segmented, caption="Otsu's Global Threshold")
    with c3: st.image(processed, caption=f"Refined Mask ({morph_op})")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.info("**Clinical Relevance:** Automated segmentation helps identify regions of interest (ROI) like bone structures or tumors while standalone Dilation/Erosion modifications provide custom margin adjustments for precise radiotherapy target volumes.")