import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# -------------------------------
# Load Model
# -------------------------------
# from ultralytics.nn.tasks import DetectionModel  # allow this class
from ultralytics import YOLO

def load_model():
    # Load Ultralytics model directly; returns a callable YOLO object
    model = YOLO("model.pt")
    return model

model = load_model()
# -------------------------------
# Define Classes
# -------------------------------
classes = ["bareland", "residential", "vegetation", "water"]

# -------------------------------
# Image Transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((640, 640)),  # match your inference image size
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------------
# Streamlit App UI
# -------------------------------
st.title("Simulated AI System for Image Detection(Drought)")
st.write("Upload a satellite image to detect land types.")

# Settings
st.sidebar.header("Settings")
img_size = st.sidebar.radio("Image Size", options=[320, 640], index=1)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25)
iou_threshold = st.sidebar.slider("IoU Threshold", 0.0, 1.0, 0.45)

# Upload Image
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Run inference
    with torch.no_grad():
        # Use Ultralytics YOLO inference directly on PIL image
        results = model(image, imgsz=img_size, conf=conf_threshold, iou=iou_threshold, verbose=False)

        res = results[0]

        # Allow dynamic classes from model if available
        model_names = getattr(res, "names", None)
        if isinstance(model_names, dict) and len(model_names) > 0:
            classes = [model_names[i] for i in sorted(model_names.keys())]

        probs = None
        pred_masks = None

        # 1) Classification
        if getattr(res, "probs", None) is not None:
            probs = res.probs.data.cpu().numpy()
        # 2) Object detection
        elif getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            plotted_bgr = res.plot()
            plotted_rgb = plotted_bgr[:, :, ::-1]
            st.image(plotted_rgb, caption="Detections", use_container_width=True)

            # Show a concise detections table
            try:
                import pandas as pd
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                names = getattr(res, "names", {})
                rows = []
                for i in range(len(xyxy)):
                    cls_name = names.get(int(clss[i]), str(int(clss[i]))) if isinstance(names, dict) else str(int(clss[i]))
                    x1, y1, x2, y2 = xyxy[i]
                    rows.append({"class": cls_name, "conf": float(confs[i]), "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)})
                if rows:
                    st.subheader("Detections")
                    st.dataframe(pd.DataFrame(rows))
            except Exception:
                pass
        # 3) Segmentation (masks)
        elif getattr(res, "masks", None) is not None and res.masks is not None:
            plotted_bgr = res.plot()
            plotted_rgb = plotted_bgr[:, :, ::-1]
            st.image(plotted_rgb, caption="Segmentation", use_container_width=True)
        else:
            st.info("No recognizable outputs (probs/boxes/masks) found in model result.")

    # Show inference bars
    if probs is not None:
        st.subheader("Inference Results")
        for idx, cls in enumerate(classes[: len(probs)]):
            confidence = float(probs[idx] * 100)
            st.write(f"{cls}: {confidence:.1f}%")
            st.progress(min(confidence / 100, 1.0))

    # Optional: show mask overlay if segmentation
    if pred_masks is not None:
        fig, ax = plt.subplots()
        ax.imshow(image)
        colors = ["yellow", "red", "green", "blue"]
        for i, mask in enumerate(pred_masks):
            ax.imshow(np.ma.masked_where(mask == 0, mask), alpha=0.4, cmap=colors[i])
        st.pyplot(fig)
