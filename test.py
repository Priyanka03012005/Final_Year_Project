# from ultralytics import YOLO
# import streamlit as st
# from PIL import Image
# import tempfile

# st.title("🌍 Disaster Detection (Drought & Wildfire)")

# # Load models
# @st.cache_resource
# def load_models():
#     drought_model = YOLO("drought_model.pt")
#     wildfire_model = YOLO("wildfire_model.pt")
#     return drought_model, wildfire_model

# drought_model, wildfire_model = load_models()

# uploaded_file = st.file_uploader("Upload Satellite Image", type=["jpg", "jpeg", "png"])

# if uploaded_file:
#     image = Image.open(uploaded_file)
#     st.image(image, caption="Uploaded Image", use_column_width=True)
#     with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
#         image.save(tmp.name)
#         image_path = tmp.name

#     st.write("Running Detection...")

#     drought_result = drought_model.predict(image_path, conf=0.5)
#     wildfire_result = wildfire_model.predict(image_path, conf=0.5)

#     # Display results
#     st.subheader("🔥 Wildfire Detection")
#     wildfire_result[0].show()
#     st.image(wildfire_result[0].plot(), use_column_width=True)

#     st.subheader("🌾 Drought Detection")
#     drought_result[0].show()
#     st.image(drought_result[0].plot(), use_column_width=True)
# from ultralytics import YOLO
# import streamlit as st
# from PIL import Image
# import tempfile

# st.set_page_config(page_title="🌍 Disaster Detection", layout="centered")
# st.title("🌍 Disaster Detection (Drought & Wildfire)")
# st.write("Upload a satellite image to detect **Wildfire** or **Drought** using trained YOLO models.")

# # -----------------------------
# # Load models
# # -----------------------------
# @st.cache_resource
# def load_models():
#     drought_model = YOLO("drought_model.pt")
#     wildfire_model = YOLO("wildfire_model.pt")
#     return drought_model, wildfire_model

# drought_model, wildfire_model = load_models()

# # -----------------------------
# # Upload section
# # -----------------------------
# uploaded_file = st.file_uploader("Upload Satellite Image", type=["jpg", "jpeg", "png"])

# if uploaded_file:
#     image = Image.open(uploaded_file)
#     st.image(image, caption="Uploaded Image", use_column_width=True)

#     with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
#         image.save(tmp.name)
#         image_path = tmp.name

#     st.write("Running Detection... ⏳")

#     # -----------------------------
#     # Model predictions
#     # -----------------------------
#     wildfire_result = wildfire_model.predict(image_path, conf=0.5)
#     drought_result = drought_model.predict(image_path, conf=0.5)

#     wildfire_detected = len(wildfire_result[0].boxes) > 0
#     drought_detected = len(drought_result[0].boxes) > 0

#     # -----------------------------
#     # Display relevant results only
#     # -----------------------------
#     if wildfire_detected:
#         st.subheader("🔥 Wildfire Detected!")
#         st.image(wildfire_result[0].plot(), caption="Wildfire Detection Result", use_column_width=True)

#     elif drought_detected:
#         st.subheader("🌾 Drought Detected!")
#         st.image(drought_result[0].plot(), caption="Drought Detection Result", use_column_width=True)

#     else:
#         st.info("✅ No Disaster Detected in this Image.")

# # -----------------------------
# # Footer
# # -----------------------------
# st.markdown("---")
# st.markdown("**Developed by Priyanka Gounder | Edge AI Disaster Detection Project**")
from ultralytics import YOLO
import streamlit as st
from PIL import Image
import tempfile

st.set_page_config(page_title="🌍 Disaster Detection", layout="centered")
st.title("🌍 Disaster Detection (Drought & Wildfire)")
st.write("Upload a satellite image to detect **Wildfire** or **Drought** using trained YOLO models.")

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
# Upload section
# -----------------------------
uploaded_file = st.file_uploader("Upload Satellite Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        image_path = tmp.name

    st.write("Running Detection... ⏳")

    # -----------------------------
    # Model predictions
    # -----------------------------
    wildfire_result = wildfire_model.predict(image_path, conf=0.5)
    drought_result = drought_model.predict(image_path, conf=0.5)

    # check detection counts (safe)
    wildfire_count = 0
    drought_count = 0
    try:
        wildfire_count = int(wildfire_result[0].boxes.shape[0])
    except Exception:
        wildfire_count = len(getattr(wildfire_result[0], "boxes", []))

    try:
        drought_count = int(drought_result[0].boxes.shape[0])
    except Exception:
        drought_count = len(getattr(drought_result[0], "boxes", []))

    # -----------------------------
    # Display relevant results only
    # -----------------------------
    if wildfire_count > 0:
        st.subheader("🔥 Wildfire Detected!")
        # plot() returns an image (numpy array) with boxes rendered
        plotted = wildfire_result[0].plot()
        st.image(plotted, caption=f"Wildfire Detection ({wildfire_count} object(s))", use_container_width=True)

        # show table of detections (name + confidence)
        df_w = wildfire_result[0].boxes.data.cpu().numpy() if hasattr(wildfire_result[0].boxes, "data") else None
        try:
            # ultralytics also exposes pandas result
            df = wildfire_result[0].pandas().xyxy[0][["name", "confidence"]]
            st.table(df)
        except Exception:
            pass

    elif drought_count > 0:
        st.subheader("🌾 Drought Detected!")
        plotted = drought_result[0].plot()
        st.image(plotted, caption=f"Drought Detection ({drought_count} object(s))", use_container_width=True)

        try:
            df = drought_result[0].pandas().xyxy[0][["name", "confidence"]]
            st.table(df)
        except Exception:
            pass

    else:
        st.info("✅ No Disaster Detected in this Image.")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("**Developed by Priyanka Gounder | Edge AI Disaster Detection Project**")
