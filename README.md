# Ortho Vision

Lightweight project for detecting bone fractures from X-ray images using a Keras model and visual explanations (Grad-CAM).

Project structure

- `app.py` — application entrypoint (API / web app).
- `models/fracture_model.h5` — trained Keras model (HDF5).
- `dataset/` — original image dataset (not included in repo).
- `utils/preprocessing.py` — image preprocessing utilities.
- `utils/prediction.py` — helper functions to run model inference.
- `utils/gradcam.py` — Grad-CAM implementation for visual explanations.
- `ar/index.html` — AR demo / front-end (static file).

Requirements

Populate `requirements.txt` with the exact packages used in your environment. Typical dependencies for this project:

- tensorflow
- numpy
- opencv-python
- pillow
- flask (or fastapi if used in `app.py`)
- matplotlib

Install (Windows cmd):

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

Quick start

1. Activate your virtual environment (see above).
2. Ensure `models/fracture_model.h5` is present in `models/`.
3. Run the app:

python app.py

4. Open browser to the address printed by the app (commonly `http://127.0.0.1:5000` or as configured).
5. The AR demo can be opened directly at `ar/index.html` if it is a static front-end.

Using the utilities

- To preprocess an image, inspect and call functions from `utils/preprocessing.py`.
- To run a prediction programmatically, import and call helpers in `utils/prediction.py` (load the model from `models/fracture_model.h5`).
- To generate Grad-CAM explanations, use `utils/gradcam.py` to create heatmaps over input images.

Notes

- `requirements.txt` is currently empty — pin and save your environment with `pip freeze > requirements.txt` after installing packages.
- Keep `models/` out of public repos if the model is sensitive; consider adding it to `.gitignore` if needed.

Contributing

Open issues or pull requests with clear descriptions. For code changes, include tests or example runs.
