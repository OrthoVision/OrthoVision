# Ortho Vision

Lightweight project for detecting bone fractures from X-ray images using a Keras model and visual explanations (Grad‑CAM).

Project structure

- `app.py` — Streamlit web UI for uploading images and visualizing predictions.
- `train_model.py` — training script (MobileNetV2 transfer learning).
- `models/fracture_model.h5` — trained Keras model (saved after training).
- `dataset/` — image dataset organized by class (not included in repo).
- `utils/preprocessing.py` — image preprocessing utilities.
- `utils/prediction.py` — helper functions for model inference (if present).
- `utils/gradcam.py` — Grad‑CAM utilities and helpers to convert heatmaps to bounding boxes and overlay boxes on images.
- `ar/index.html` — AR demo / front-end (static file).

Requirements

Populate `requirements.txt` with the exact packages used in your environment. Typical dependencies for this project:

- tensorflow (or `tensorflow-cpu` if GPU not available)
- keras
- numpy
- opencv-python
- pillow
- streamlit
- matplotlib
- scikit-learn

Note: TensorFlow supports specific Python versions. If you use a very recent Python (e.g. 3.14), TensorFlow may not provide prebuilt wheels — prefer Python 3.10 or 3.11 for best compatibility.

Quick install (Windows, cmd.exe)

1. Create and activate a virtual environment

    ```cmd
    python -m venv venv
    venv\Scripts\activate
    ```

2. Upgrade pip/tools and install packages (use `python -m pip` to avoid "pip not found")

    ```cmd
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install -r requirements.txt
    ```

If you don't have a `requirements.txt` yet, install common packages directly:

```cmd
python -m pip install tensorflow keras numpy opencv-python pillow streamlit matplotlib scikit-learn
```

Save your environment:

```cmd
python -m pip freeze > requirements.txt
```

Training

1. Prepare dataset in `dataset/train/<class_name>/...` and `dataset/validation/<class_name>/...`.
2. Ensure `models/` directory exists:

    ```cmd
    mkdir models
    ```

3. Run training (this script performs staged training and saves `models/best_model.h5` and final `models/fracture_model.h5`):

    ```cmd
    python train_model.py
    ```

Notes about training

- The training script uses `keras.applications.mobilenet_v2.preprocess_input` for correct preprocessing.
- It prints `Class indices:` and `Train class distribution:` at startup — check these to confirm label order (important for interpretation).
- If the dataset is imbalanced, the training script computes class weights automatically (requires `scikit-learn`) and uses callbacks (ModelCheckpoint, ReduceLROnPlateau, EarlyStopping).
- You can adjust `initial_epochs` and `fine_tune_epochs` in `train_model.py` to train longer.

Running the app (Streamlit)

1. Activate your virtual environment.
2. Start the app:

    ```cmd
    streamlit run app.py
    ```

3. Upload an X‑ray image in the web UI. The app will show the raw model output and a user-friendly result.

Prediction interpretation

- Keras `flow_from_directory` assigns class indices based on folder order (alphabetical). The training script prints the mapping (e.g. `{'fracture': 0, 'normal': 1}`).
- The Streamlit app interprets fracture probability as `1 - model_output` by default (so a displayed fracture probability > 50% indicates fracture). If you prefer the model output to be `P(fracture) > 0.5`, either:
  - Rename/reorder training folders so `fracture` maps to index 1 before training, or
  - Modify `app.py` to interpret predictions differently.

Grad‑CAM and bounding box visualization

- The app uses `utils/gradcam.py` to compute a Grad‑CAM heatmap for the uploaded image, converts the heatmap to a bounding box, and overlays a red box on the original image to highlight the activated region.
- You can tune the detection behavior in `utils/gradcam.py`:
  - `threshold` or percentile used when converting heatmap to a mask
  - `min_area` to ignore small activations
  - smoothing / morphological parameters used before contour detection

Troubleshooting

- If the app always predicts the same class:
  - Check `Class indices:` and `Train class distribution:` printed by the training script.
  - Ensure preprocessing used in inference is identical to training (`preprocess_input`).
  - Try stronger augmentation, class weighting, oversampling, or focal loss for imbalanced datasets.
  - Increase epochs and fine-tune more layers.

- If TensorFlow install fails on your Python version, create a venv with Python 3.10/3.11 and reinstall.

Git and sensitive files

- `models/` and `dataset/` are large or sensitive. `.gitignore` excludes `models/*.h5` and `dataset/` by default. Do not commit trained models if they are private or large.

Contributing

Open issues or pull requests with clear descriptions. For code changes, include a brief test or example run showing the change.

License

Add a LICENSE file appropriate to your project.
