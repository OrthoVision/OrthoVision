import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from utils.preprocessing import preprocess_image  # Ensure this is the updated version
from utils.gradcam import generate_gradcam, heatmap_to_bbox, overlay_box_on_image

# -----------------------------
# Load trained model
# -----------------------------
MODEL_PATH = "models/fracture_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(page_title="ORTHO VISION", layout="wide")
st.title("ORTHO VISION – AI Bone Fracture Detection")
st.warning("Educational use only. Not a medical diagnosis.")

# -----------------------------
# Upload X-ray Image
# -----------------------------
uploaded_file = st.file_uploader("Upload X-ray Image (jpg/png)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded X-ray", width=300)

    # -----------------------------
    # Analyze Button
    # -----------------------------
    if st.button("Analyze"):
        # Preprocess image
        processed = preprocess_image(image)  # Already batched

        # Predict
        prediction = model.predict(processed)[0][0]

        # Debug: raw prediction
        st.write(f"Raw model output: {prediction:.4f}")

        # Interpret prediction according to training class indices
        # If your training used folders such that {'fracture': 0, 'normal': 1},
        # model.predict(...) returns P(class=1 == normal). To show fracture probability:
        fracture_prob = 1.0 - prediction
        fracture_conf = fracture_prob * 100

        # Display result (using fracture probability)
        if fracture_prob > 0.5:
            st.error(f"🟥 Fracture Detected ({fracture_conf:.2f}%)")
        else:
            st.success(f"🟩 No Fracture Detected ({100.0 - fracture_conf:.2f}%)")

        # Small note to help debugging label mapping
        st.caption("Note: interpreting fracture probability as 1 - model_output. If you prefer model output >0.5 to mean fracture, retrain with flipped folder order or adjust label mapping.")

        # Attempt to produce Grad-CAM heatmap and bounding box, then show boxed image
        try:
            # try to pick a reasonable last conv layer name automatically
            last_conv = None
            for layer in reversed(model.layers):
                try:
                    if len(layer.output_shape) == 4:
                        last_conv = layer.name
                        break
                except Exception:
                    continue

            heatmap = generate_gradcam(model, processed, last_conv_layer=last_conv)
            bbox = heatmap_to_bbox(heatmap, original_size=image.size, threshold=0.4, min_area=100)
            boxed_img = overlay_box_on_image(image, bbox, color=(255, 0, 0), thickness=4)

            if bbox is not None:
                st.image(boxed_img, caption="Highlighted fracture region", width=300)
            else:
                st.info("No strong activation region found to highlight.")
        except Exception as e:
            st.write("Grad-CAM visualization failed:", str(e))

# -----------------------------
# 3D AR Visualization Placeholder
# -----------------------------
st.markdown("---")
st.header("3D Bone Visualization (Augmented Reality)")
st.info("3D AR feature coming soon! You can visualize the detected fracture in 3D here.")
st.write("Integration with Three.js / AR.js can go here.")

# -----------------------------
# Footer / Disclaimer
# -----------------------------
st.markdown("---")
st.markdown(
    "**Disclaimer:** This tool is for educational purposes only and "
    "does not replace professional medical diagnosis."
)
