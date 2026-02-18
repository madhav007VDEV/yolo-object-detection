import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
from PIL import Image

st.title("🎯 YOLOv8 Object Detection")
st.write("Detect 80 different types of objects in real-time!")

@st.cache_resource
def load_yolo_model():
    return YOLO('yolov8n.pt') # Load nano model for speed

model = load_yolo_model()

choice = st.radio("Input Source", ("Image Upload", "Webcam (Experimental)"))

if choice == "Image Upload":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        # Convert to BGR for YOLO/OpenCV
        frame = np.array(image)
        
        # Run inference
        results = model(frame)
        
        # Plot results
        res_plotted = results[0].plot()
        st.image(res_plotted, caption="Detected Objects", channels="BGR")
