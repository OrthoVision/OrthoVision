import cv2
import numpy as np
from PIL import Image

def preprocess_image(image):
    """
    Preprocess X-ray image for fracture detection with enhanced feature preservation.

    Steps:
    1. Convert to grayscale
    2. Apply Gaussian Blur for noise reduction
    3. Apply CLAHE for contrast enhancement
    4. Optionally apply unsharp masking to preserve edges
    5. Resize to 224x224
    6. Normalize pixel values
    7. Convert to 3-channel and batch dimension
    """

    # Convert PIL image to numpy array
    if isinstance(image, Image.Image):
        image = np.array(image)

    # Handle different input formats (RGB or BGR)
    if len(image.shape) == 3:
        # If it's RGB (from PIL), convert RGB -> BGR for OpenCV, then to grayscale
        if image.shape[2] == 3:
            # Assuming PIL images are RGB
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Gaussian blur for noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)

    # Optional: Unsharp masking to enhance edges (helps with fracture detection)
    gaussian = cv2.GaussianBlur(enhanced, (5, 5), 0)
    unsharp = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    unsharp = np.clip(unsharp, 0, 255).astype(np.uint8)

    # Resize to model input size
    resized = cv2.resize(unsharp, (224, 224))

    # Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0

    # Convert to 3-channel (replicate grayscale to all channels)
    processed_image = np.stack((normalized,) * 3, axis=-1)

    # Add batch dimension
    processed_image = np.expand_dims(processed_image, axis=0)  # shape=(1,224,224,3)

    return processed_image
