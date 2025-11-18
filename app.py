import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

# Page configuration
st.set_page_config(
    page_title="Solar Panel Defect Detection",
    page_icon="☀️",
    layout="wide"
)

# Title and description
st.title("☀️ Solar Panel Dust & Crack Detection System")
st.markdown("""
This AI-powered system detects **cracks** and **dust** on solar panels using computer vision techniques.
Upload an image of a solar panel to get started!
""")

# Sidebar for parameters
st.sidebar.header("⚙️ Detection Parameters")
st.sidebar.markdown("---")

# Crack detection parameters
st.sidebar.subheader("Crack Detection")
canny_threshold1 = st.sidebar.slider("Canny Threshold 1", 50, 200, 100)
canny_threshold2 = st.sidebar.slider("Canny Threshold 2", 100, 300, 200)
min_crack_area = st.sidebar.slider("Min Crack Area", 50, 500, 200)

# Dust detection parameters
st.sidebar.subheader("Dust Detection")
dust_threshold = st.sidebar.slider("Dust Threshold", 0, 255, 150)
min_dust_area = st.sidebar.slider("Min Dust Area", 100, 1000, 300)

st.sidebar.markdown("---")
st.sidebar.info("💡 Adjust parameters for optimal detection based on your images")


class SolarPanelDetector:
    """Main class for solar panel defect detection"""
    
    def __init__(self):
        self.original_image = None
        self.gray_image = None
        self.crack_mask = None
        self.dust_mask = None
        
    def preprocess_image(self, image):
        """Preprocessing pipeline for the input image"""
        # Convert to RGB if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
        
        self.original_image = image.copy()
        self.gray_image = denoised
        
        return denoised
    
    def detect_cracks(self, canny_low, canny_high, min_area):
        """Detect cracks using edge detection and contour analysis"""
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(self.gray_image, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(blurred, canny_low, canny_high)
        
        # Morphological operations to connect broken edges
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours based on crack characteristics
        crack_contours = []
        crack_mask = np.zeros_like(self.gray_image)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / (min(w, h) + 1e-5)
            
            # Cracks are elongated (high aspect ratio)
            if aspect_ratio > 3 and area < 5000:
                crack_contours.append(contour)
                cv2.drawContours(crack_mask, [contour], -1, 255, -1)
        
        self.crack_mask = crack_mask
        return crack_contours, crack_mask
    
    def detect_dust(self, threshold_value, min_area):
        """Detect dust using adaptive thresholding and color analysis"""
        # Method 1: Adaptive thresholding
        blurred = cv2.GaussianBlur(self.gray_image, (7, 7), 0)
        
        # Apply Otsu's thresholding
        _, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Method 2: Manual threshold
        _, manual_mask = cv2.threshold(self.gray_image, threshold_value, 255, cv2.THRESH_BINARY_INV)
        
        # Combine both methods
        dust_mask = cv2.bitwise_and(otsu_mask, manual_mask)
        
        # Morphological operations to remove noise
        kernel = np.ones((5, 5), np.uint8)
        dust_mask = cv2.morphologyEx(dust_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        dust_mask = cv2.morphologyEx(dust_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Find dust regions
        contours, _ = cv2.findContours(dust_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter small regions
        filtered_mask = np.zeros_like(dust_mask)
        dust_regions = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                dust_regions.append(contour)
                cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        
        self.dust_mask = filtered_mask
        return dust_regions, filtered_mask
    
    def calculate_severity(self, mask):
        """Calculate defect severity based on affected area"""
        total_pixels = mask.shape[0] * mask.shape[1]
        defect_pixels = np.sum(mask > 0)
        percentage = (defect_pixels / total_pixels) * 100
        
        if percentage < 1:
            severity = "None/Minimal"
            color = (0, 255, 0)  # Green
        elif percentage < 5:
            severity = "Minor"
            color = (255, 255, 0)  # Yellow
        elif percentage < 15:
            severity = "Moderate"
            color = (255, 165, 0)  # Orange
        else:
            severity = "Severe"
            color = (255, 0, 0)  # Red
        
        return severity, percentage, color
    
    def annotate_image(self, crack_contours, dust_regions):
        """Create annotated output image"""
        output = self.original_image.copy()
        
        # Draw crack detections in red
        for contour in crack_contours:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(output, "CRACK", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 0, 255), 2)
        
        # Draw dust detections in yellow
        for contour in dust_regions:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(output, "DUST", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 255, 255), 2)
        
        return output


# File uploader
uploaded_file = st.file_uploader("📤 Upload Solar Panel Image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create detector instance
    detector = SolarPanelDetector()
    
    # Process image
    with st.spinner("🔄 Processing image..."):
        # Preprocess
        preprocessed = detector.preprocess_image(image)
        
        # Detect cracks
        crack_contours, crack_mask = detector.detect_cracks(
            canny_threshold1, canny_threshold2, min_crack_area
        )
        
        # Detect dust
        dust_regions, dust_mask = detector.detect_dust(dust_threshold, min_dust_area)
        
        # Calculate severity
        crack_severity, crack_percentage, crack_color = detector.calculate_severity(crack_mask)
        dust_severity, dust_percentage, dust_color = detector.calculate_severity(dust_mask)
        
        # Create annotated image
        annotated = detector.annotate_image(crack_contours, dust_regions)
    
    # Display results
    st.success("✅ Analysis Complete!")
    
    # Create columns for layout
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📸 Original Image")
        st.image(image, use_container_width=True)
    
    with col2:
        st.subheader("🔍 Crack Detection")
        crack_visual = cv2.cvtColor(crack_mask, cv2.COLOR_GRAY2RGB)
        crack_visual[:, :, 1:] = 0  # Keep only red channel
        st.image(crack_visual, use_container_width=True)
    
    with col3:
        st.subheader("💨 Dust Detection")
        dust_visual = cv2.cvtColor(dust_mask, cv2.COLOR_GRAY2RGB)
        dust_visual[:, :, 0] = 0  # Remove red channel
        dust_visual[:, :, 2] = 0  # Remove blue channel
        st.image(dust_visual, use_container_width=True)
    
    # Annotated result
    st.subheader("🎯 Detection Results")
    st.image(annotated, use_container_width=True)
    
    # Analysis report
    st.markdown("---")
    st.header("📊 Analysis Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            label="🔴 Crack Detection",
            value=crack_severity,
            delta=f"{crack_percentage:.2f}% affected"
        )
        st.metric(
            label="Cracks Found",
            value=len(crack_contours)
        )
    
    with col2:
        st.metric(
            label="🟡 Dust Detection",
            value=dust_severity,
            delta=f"{dust_percentage:.2f}% coverage"
        )
        st.metric(
            label="Dust Regions",
            value=len(dust_regions)
        )
    
    # Maintenance recommendations
    st.markdown("---")
    st.header("🔧 Maintenance Recommendations")
    
    recommendations = []
    
    if crack_severity in ["Moderate", "Severe"]:
        recommendations.append("🚨 **URGENT**: Cracks detected! Panel replacement recommended.")
        recommendations.append("⚠️ Risk of electrical failure and power loss.")
    elif crack_severity == "Minor":
        recommendations.append("⚠️ Minor cracks detected. Monitor closely and schedule inspection.")
    
    if dust_severity in ["Moderate", "Severe"]:
        recommendations.append("🧹 **CLEANING REQUIRED**: Significant dust accumulation detected.")
        recommendations.append(f"📉 Estimated efficiency loss: {dust_percentage * 0.4:.1f}%")
    elif dust_severity == "Minor":
        recommendations.append("🧹 Light cleaning recommended to maintain optimal efficiency.")
    
    if not recommendations:
        recommendations.append("✅ Panel appears to be in good condition!")
        recommendations.append("💡 Continue regular maintenance schedule.")
    
    for rec in recommendations:
        st.markdown(rec)
    
    # Download button
    st.markdown("---")
    
    # Convert annotated image for download
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.jpg', annotated_bgr)
    
    st.download_button(
        label="📥 Download Annotated Image",
        data=buffer.tobytes(),
        file_name="solar_panel_detection_result.jpg",
        mime="image/jpeg"
    )

else:
    # Instructions when no file is uploaded
    st.info("👆 Please upload a solar panel image to begin analysis")
    
    st.markdown("---")
    st.subheader("📖 How to Use")
    st.markdown("""
    1. **Upload** a solar panel image (JPG/PNG format)
    2. **Adjust** detection parameters in the sidebar if needed
    3. **View** automatic crack and dust detection results
    4. **Download** the annotated image for your records
    
    **Tips for best results:**
    - Use clear, well-lit images
    - Ensure the solar panel fills most of the frame
    - Avoid reflections and shadows
    """)
    
    st.markdown("---")
    st.subheader("🔬 Detection Methods")
    st.markdown("""
    **Crack Detection:**
    - Canny Edge Detection
    - Morphological Operations
    - Contour Analysis with Aspect Ratio Filtering
    
    **Dust Detection:**
    - Adaptive Thresholding
    - Otsu's Method
    - Region-based Segmentation
    """)