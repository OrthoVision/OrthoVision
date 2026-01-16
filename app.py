import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from utils.preprocessing import preprocess_image  # Ensure this is the updated version
from utils.gradcam import generate_gradcam, heatmap_to_bbox, overlay_box_on_image
import subprocess
import sys
import os
import pathlib
import base64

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

    # save uploaded file to disk for processing
    uploads_dir = os.path.join(os.getcwd(), "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    fname = pathlib.Path(uploaded_file.name).name
    saved_path = os.path.join(uploads_dir, fname)
    with open(saved_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Automatically generate 3D model (runs ar/generate_3d.py)
    ar_out_dir = os.path.join(os.getcwd(), "ar", "models_3d")
    os.makedirs(ar_out_dir, exist_ok=True)
    out_basename = pathlib.Path(fname).stem + ".glb"
    out_path = os.path.join(ar_out_dir, out_basename)

    st.info("Generating 3D model from the uploaded image — this may take a while on first run (downloading MiDaS, model weights, and running reconstruction).")
    with st.spinner("Running 3D reconstruction..."):
        try:
            # call the generator script using the same Python executable
            proc = subprocess.run([sys.executable, os.path.join("ar", "generate_3d.py"), saved_path, out_path], capture_output=True, text=True, timeout=1800)
            if proc.returncode != 0:
                st.error("3D generation failed. See error output below:")
                st.text(proc.stdout)
                st.text(proc.stderr)
            else:
                st.success(f"3D model generated: {out_path}")
                # provide download button
                try:
                    with open(out_path, "rb") as gf:
                        glb_bytes = gf.read()
                    st.download_button("Download GLB", data=glb_bytes, file_name=out_basename, mime="model/gltf-binary")

                    # Inline 3D preview in Streamlit using model-viewer (base64-embedded)
                    try:
                        import streamlit.components.v1 as components
                        b64 = base64.b64encode(glb_bytes).decode('ascii')
                        model_viewer = f"""
                        <script type="module" src="https://unpkg.com/@google/model-viewer/dist/model-viewer.min.js"></script>
                        <model-viewer src="data:model/gltf-binary;base64,{b64}" alt="3D model" camera-controls ar ar-modes="scene-viewer webxr quick-look" style="width:100%;height:480px;background:#111"></model-viewer>
                        """
                        components.html(model_viewer, height=520)
                    except Exception as e:
                        st.warning("In-app 3D preview failed: " + str(e))
                except Exception as e:
                    st.warning("Could not read generated GLB for download: " + str(e))

                st.markdown("**View in browser / AR**")
                st.write("To preview in a browser or mobile AR, serve the `ar/` folder and open the viewer:")
                st.code("cd ar && python -m http.server 8000\n# then open http://localhost:8000/view.html?model=%s" % pathlib.Path(out_basename).stem)
                st.info("If you want automatic in-app preview, consider running a lightweight server to serve the ar/ folder or embedding the model as a data URL (may be large).")
        except subprocess.TimeoutExpired:
            st.error("3D generation timed out (more than 30 minutes). Try running the script locally or increasing timeout).")
        except Exception as e:
            st.error(f"Unexpected error while generating 3D model: {e}")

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
