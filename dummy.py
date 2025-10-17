from ultralytics import YOLO
import streamlit as st
from PIL import Image
import tempfile
import pandas as pd

st.set_page_config(page_title="🌍 Disaster Detection", layout="centered")
st.title("🌍 Disaster Detection (Drought & Wildfire)")
st.write("Upload a satellite image. Detected disasters will be displayed with full details.")

# -----------------------------
# Load models
# -----------------------------
@st.cache_resource
def load_models():
    drought_model = YOLO("drought_model.pt")
    wildfire_model = YOLO("wildfire_model.pt")
    return drought_model, wildfire_model

drought_model, wildfire_model = load_models()

# -----------------------------
# Upload image
# -----------------------------
uploaded_file = st.file_uploader("Upload Satellite Image", type=["jpg", "jpeg", "png"])

def get_detection_details(result):
    """Extract detection details into a DataFrame"""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    data = []
    for box, conf, cls in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
        data.append({
            "name": result.names[int(cls)],
            "confidence": float(conf),
            "xmin": int(box[0]),
            "ymin": int(box[1]),
            "xmax": int(box[2]),
            "ymax": int(box[3])
        })
    return pd.DataFrame(data)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=400)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        image_path = tmp.name

    st.write("Running Detection... ⏳")

    # -----------------------------
    # Run predictions
    # -----------------------------
    wildfire_result = wildfire_model.predict(image_path, conf=0.5)
    drought_result = drought_model.predict(image_path, conf=0.5)

    # -----------------------------
    # Check detections
    # -----------------------------
    wildfire_detected = len(wildfire_result[0].boxes) > 0
    drought_detected = len(drought_result[0].boxes) > 0

    if not wildfire_detected and not drought_detected:
        st.info("✅ No Disaster Detected in this Image.")
    else:
        # Both detected: show side by side
        if wildfire_detected and drought_detected:
            wildfire_conf = wildfire_result[0].boxes.conf.max().item()
            drought_conf = drought_result[0].boxes.conf.max().item()
            st.subheader(f"Disasters Detected! (Wildfire: {wildfire_conf:.2f}, Drought: {drought_conf:.2f})")

            col1, col2 = st.columns(2)

            with col1:
                st.warning("🔥 Wildfire Detected!")
                plotted_w = wildfire_result[0].plot()
                st.image(plotted_w, caption="Wildfire Detection", width=300)
                df_w = get_detection_details(wildfire_result[0])
                if df_w is not None:
                    st.table(df_w)

            with col2:
                st.warning("🌾 Drought Detected!")
                plotted_d = drought_result[0].plot()
                st.image(plotted_d, caption="Drought Detection", width=300)
                df_d = get_detection_details(drought_result[0])
                if df_d is not None:
                    st.table(df_d)

        # Only wildfire
        elif wildfire_detected:
            wildfire_conf = wildfire_result[0].boxes.conf.max().item()
            st.warning(f"🔥 Wildfire Detected! Highest Confidence: {wildfire_conf:.2f}")
            plotted = wildfire_result[0].plot()
            st.image(plotted, caption="Wildfire Detection", width=400)
            df_w = get_detection_details(wildfire_result[0])
            if df_w is not None:
                st.table(df_w)

        # Only drought
        elif drought_detected:
            drought_conf = drought_result[0].boxes.conf.max().item()
            st.warning(f"🌾 Drought Detected! Highest Confidence: {drought_conf:.2f}")
            plotted = drought_result[0].plot()
            st.image(plotted, caption="Drought Detection", width=400)
            df_d = get_detection_details(drought_result[0])
            if df_d is not None:
                st.table(df_d)

        # General alert
        st.success("🚨 Alert: Disaster detected! Take necessary action.")
