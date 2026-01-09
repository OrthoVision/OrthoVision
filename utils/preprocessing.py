import cv2
import numpy as np
from PIL import Image

def preprocess_image(image):
    """
    Preprocess X-ray image for fracture detection

    Steps:
    1. Convert to grayscale
    2. Apply Gaussian Blur
    3. Apply CLAHE
    4. Resize to 224x224
    5. Normalize pixel values
    6. Convert to 3-channel and batch dimension
    """

    # Convert PIL image to numpy array
    if isinstance(image, Image.Image):
        image = np.array(image)

    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5,5), 0)

    # CLAHE (contrast enhancement)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(blurred)

    # Resize
    resized = cv2.resize(enhanced, (224,224))

    # Normalize
    normalized = resized / 255.0

    # Convert to 3-channel
    processed_image = np.stack((normalized,)*3, axis=-1)

    # Add batch dimension
    processed_image = np.expand_dims(processed_image, axis=0)  # shape=(1,224,224,3)

    return processed_image
