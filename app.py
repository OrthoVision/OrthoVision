import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from utils.preprocessing import preprocess_image
from utils.fracture_detection import (
    generate_enhanced_gradcam,
    extract_precise_bbox,
    extract_contour_mask,
    overlay_highlight_on_image,
    get_confidence_metrics
)
from utils.visualization import (
    create_heatmap_overlay,
    create_side_by_side_comparison,
    create_diagnostic_plot,
    highlight_multiple_regions
)
import subprocess
import sys
import os
import pathlib
import base64
import tempfile

# -----------------------------
# Model loading (lazy)
# -----------------------------
MODEL_PATH = "models/fracture_model.h5"


@st.cache_resource(show_spinner=False)
def _load_keras_model(model_path: str):
    return tf.keras.models.load_model(model_path)


def _resolve_model_path(uploaded_model_file):
    """Return a filesystem path for the model to load, or None if unavailable."""
    # Prefer a previously uploaded model in this session.
    session_path = st.session_state.get("uploaded_model_path")
    if session_path and os.path.exists(session_path):
        return session_path

    # Fall back to repo default if present.
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH

    # If user uploaded a model file this run, save to a temp file.
    if uploaded_model_file is not None:
        suffix = ".h5"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_model_file.getbuffer())
            st.session_state.uploaded_model_path = tmp.name
            return tmp.name

    return None

# Initialize session state for fracture detection results
if 'fracture_detected' not in st.session_state:
    st.session_state.fracture_detected = False
if 'bbox' not in st.session_state:
    st.session_state.bbox = None
if 'highlighted_img' not in st.session_state:
    st.session_state.highlighted_img = None
if 'fracture_conf' not in st.session_state:
    st.session_state.fracture_conf = 0.0
if 'metrics' not in st.session_state:
    st.session_state.metrics = None

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(page_title="ORTHO VISION", layout="wide")
st.title("ORTHO VISION – AI Bone Fracture Detection")
st.warning("Educational use only. Not a medical diagnosis.")

# -----------------------------
# Model selection
# -----------------------------
with st.expander("🧠 Model Setup", expanded=True):
    st.write("This app needs a trained Keras model file to run fracture detection.")
    st.caption("If you deleted `models/fracture_model.h5`, upload it here or retrain the model.")

    uploaded_model = st.file_uploader(
        "Upload trained model (.h5)",
        type=["h5", "hdf5"],
        key="model_uploader",
        help="Upload your trained fracture model (Keras .h5).",
    )

    model_path_to_use = _resolve_model_path(uploaded_model)
    model = None
    if model_path_to_use:
        try:
            model = _load_keras_model(model_path_to_use)
            st.success(f"Model loaded: {os.path.basename(model_path_to_use)}")
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            model = None
    else:
        st.warning("No model found. Fracture detection is disabled until you upload a model.")
        st.markdown("To retrain: run `python train_model_fixed.py` (requires dataset present).")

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

    # -----------------------------
    # Analyze Button
    # -----------------------------
    if st.button("Analyze"):
        if model is None:
            st.error("No trained model is loaded. Upload `fracture_model.h5` in 'Model Setup' first.")
            st.stop()

        with st.spinner("Analyzing X-ray image..."):
            # Preprocess image
            processed = preprocess_image(image)

            # Predict
            prediction = model.predict(processed)[0][0]

            # Interpret prediction
            fracture_prob = 1.0 - prediction
            fracture_conf = fracture_prob * 100

            # Display prediction result
            col1, col2 = st.columns(2)
            
            with col1:
                if fracture_prob > 0.5:
                    st.error(f"⚠️ FRACTURE DETECTED\n\nConfidence: {fracture_conf:.2f}%")
                else:
                    st.success(f"✅ NO FRACTURE DETECTED\n\nConfidence: {(100.0 - fracture_conf):.2f}%")

            with col2:
                st.metric("Fracture Probability", f"{fracture_conf:.2f}%")

            # Generate enhanced Grad-CAM heatmap
            try:
                # Find last conv layer
                last_conv = None
                for layer in reversed(model.layers):
                    try:
                        if len(layer.output_shape) == 4:
                            last_conv = layer.name
                            break
                    except Exception:
                        continue

                st.info("🔍 Generating fracture localization heatmap...")
                
                # Generate enhanced Grad-CAM
                heatmap, conv_outputs = generate_enhanced_gradcam(
                    model, 
                    processed, 
                    last_conv_layer=last_conv
                )

                # Extract precise bounding box
                bbox, mask = extract_precise_bbox(
                    heatmap,
                    original_size=image.size,
                    threshold=0.35,
                    min_area=50,
                    use_morphology=True,
                    gaussian_sigma=1.5
                )

                # Extract contour mask
                mask_full, contours = extract_contour_mask(
                    heatmap,
                    original_size=image.size,
                    threshold=0.35,
                    min_area=50
                )

                # Create highlighted image
                highlighted_img = overlay_highlight_on_image(
                    image,
                    bbox=bbox,
                    mask=mask_full,
                    contours=contours,
                    use_bbox=True,
                    use_mask=True,
                    use_contour=True,
                    alpha=0.35
                )

                # Store results in session state
                st.session_state.fracture_detected = True
                st.session_state.bbox = bbox
                st.session_state.highlighted_img = highlighted_img
                st.session_state.fracture_conf = fracture_conf

                # Display highlighted image
                st.image(highlighted_img, caption="Fracture Region Highlighted (Green: Heatmap, Blue: Bounding Box)", width=400)

                # Get confidence metrics
                metrics = get_confidence_metrics(heatmap, bbox)
                st.session_state.metrics = metrics
                
                # Display detailed metrics
                with st.expander("📊 Detection Metrics & Details", expanded=False):
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Mean Activation", f"{metrics['mean_activation']:.3f}")
                    col2.metric("Max Activation", f"{metrics['max_activation']:.3f}")
                    col3.metric("Region Coverage", f"{metrics['coverage']:.1%}")
                    col4.metric("Confidence Score", f"{metrics['confidence_score']:.1f}/100")

                # Display bounding box coordinates
                if bbox is not None:
                    x, y, w, h = bbox
                    with st.expander("📍 Fracture Location Details", expanded=False):
                        st.write(f"**Bounding Box Coordinates:**")
                        st.write(f"- X Position: {x} pixels")
                        st.write(f"- Y Position: {y} pixels")
                        st.write(f"- Width: {w} pixels")
                        st.write(f"- Height: {h} pixels")
                        st.write(f"- Region Area: {w * h} sq. pixels")
                        
                        # Calculate relative position in image
                        img_w, img_h = image.size
                        rel_x = (x + w/2) / img_w
                        rel_y = (y + h/2) / img_h
                        st.write(f"\n**Relative Position (center of region):**")
                        st.write(f"- Horizontal: {rel_x:.1%} from left")
                        st.write(f"- Vertical: {rel_y:.1%} from top")
                else:
                    st.warning("⚠️ No clear fracture region was detected. The model prediction may indicate a borderline case.")

            except Exception as e:
                st.error(f"❌ Fracture localization failed: {str(e)}")
                import traceback
                with st.expander("Error Details"):
                    st.write(traceback.format_exc())

    # -----------------------------
    # 3D model generation (can run with or without fracture detection)
    # -----------------------------
    st.markdown("---")
    st.subheader("🦴 3D Full Leg Bone Visualization")
    st.write("**Clean anatomical bone material** (adds red highlight if a fracture region is available)")

    if st.session_state.fracture_detected and st.session_state.bbox is not None:
        st.info(f"✓ Using detected fracture region {st.session_state.bbox} for 3D highlighting")
    else:
        st.caption("No fracture region available yet. Run Analyze (with a model) to enable red highlighting.")

    if st.button("🎨 Generate 3D Full Leg Model"):
            ar_out_dir = os.path.join(os.getcwd(), "ar", "models_3d")
            os.makedirs(ar_out_dir, exist_ok=True)
            out_basename = pathlib.Path(fname).stem + ".glb"
            out_path = os.path.join(ar_out_dir, out_basename)

            st.info("🦴 Generating full leg 3D model with clean material and fracture highlighting...")
            st.write("This will create a clean anatomical 3D representation of the leg bones.")
            
            # Prepare fracture regions as JSON
            import json
            fracture_regions_json = None
            if st.session_state.bbox is not None:
                fracture_regions_json = json.dumps([list(st.session_state.bbox)])
                st.write(f"🔴 Fracture region {st.session_state.bbox} will be highlighted in red on the 3D model")
            
            with st.spinner("Running 3D reconstruction..."):
                try:
                    # Build command with bone type and fracture regions (use -u for unbuffered output)
                    cmd = [
                        sys.executable, "-u", 
                        os.path.join("ar", "generate_3d.py"), 
                        "--input", saved_path, 
                        "--output", out_path,
                        "--bone-type", "foot"  # Always use full leg
                    ]
                    if fracture_regions_json:
                        cmd.extend(["--fracture-regions", fracture_regions_json])
                    
                    st.write(f"Running command: {' '.join(cmd)}")
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                    
                    # Always show output for debugging
                    with st.expander("📋 Generation Process Output", expanded=False):
                        if proc.stdout:
                            st.text("STDOUT:")
                            st.code(proc.stdout)
                        if proc.stderr:
                            st.text("STDERR:")
                            st.code(proc.stderr)
                        st.text(f"Return code: {proc.returncode}")
                    
                    if proc.returncode != 0:
                        st.error("❌ 3D generation failed!")
                    else:
                        st.success("✅ Full leg model generated successfully!")
                        st.write("The 3D model shows clean anatomical bone material with fracture highlights.")
                        try:
                            with open(out_path, "rb") as gf:
                                glb_bytes = gf.read()
                            st.download_button("⬇️ Download 3D Model (GLB)", data=glb_bytes, file_name=out_basename, mime="model/gltf-binary")

                            # Inline 3D preview in Streamlit
                            try:
                                import streamlit.components.v1 as components
                                b64 = base64.b64encode(glb_bytes).decode('ascii')
                                model_viewer = f"""
                                <script type="module" src="https://unpkg.com/@google/model-viewer/dist/model-viewer.min.js"></script>
                                <model-viewer src="data:model/gltf-binary;base64,{b64}" alt="3D Bone Model" camera-controls ar ar-modes="scene-viewer webxr quick-look" style="width:100%;height:480px;background:#000"></model-viewer>
                                """
                                components.html(model_viewer, height=520)
                                st.caption("🦴 Full leg bone structure | 🔴 Red areas = detected fractures")
                                st.info("💡 Rotate and zoom to inspect the 3D leg bones. Hold mouse to rotate.")
                            except Exception as e:
                                st.warning("In-app 3D preview failed: " + str(e))
                        except Exception as e:
                            st.warning("Could not read generated GLB: " + str(e))

                        st.markdown("**📱 View in AR on Mobile**")
                        st.info("Download the .glb file and view it in AR using AR apps or by serving the ar/ folder locally.")
                except subprocess.TimeoutExpired:
                    st.error("3D generation timed out (>30 min).")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

# -----------------------------
# Footer / Disclaimer
# -----------------------------
st.markdown("---")
st.markdown(
    "**Disclaimer:** This tool is for educational purposes only and "
    "does not replace professional medical diagnosis."
)
