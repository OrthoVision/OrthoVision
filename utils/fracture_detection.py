"""
Enhanced fracture detection and visualization module.
Provides accurate fracture localization and highlighting on X-ray images.
"""

import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage


def generate_enhanced_gradcam(model, image, last_conv_layer=None):
    """
    Generate enhanced Grad-CAM with better feature extraction.
    
    Args:
        model: keras model
        image: preprocessed image batch (1,H,W,3)
        last_conv_layer: optional layer name
    
    Returns:
        heatmap: normalized 2D array (0-1)
        conv_outputs: the raw feature maps for additional analysis
    """
    if last_conv_layer is None:
        last_conv_layer = _find_last_conv_layer(model)
    
    if last_conv_layer is None:
        # Fallback: try to find ANY layer we can use
        print("Warning: Could not find a conv layer. Trying alternative approach...")
        for layer in reversed(model.layers):
            try:
                # Try to use this layer
                test_model = tf.keras.models.Model([model.inputs], [layer.output, model.output])
                test_output = test_model(image)
                if len(test_output) == 2:
                    conv_out, pred_out = test_output
                    # Check if output is suitable (at least 2D)
                    if hasattr(conv_out, 'shape') and len(conv_out.shape) >= 2:
                        last_conv_layer = layer.name
                        print(f"Using layer: {last_conv_layer}")
                        break
            except Exception as e:
                continue
        
        if last_conv_layer is None:
            raise ValueError("Could not find a suitable layer for Grad-CAM visualization. The model may not be compatible.")
    
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer).output, model.output]
    )
    
    image_tensor = tf.convert_to_tensor(image)
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        loss = predictions[:, 0]
    
    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradients are None. The model may not support gradient computation.")
    
    # Handle different output shapes
    conv_shape = conv_outputs.shape
    if len(conv_shape) == 4:
        # Standard 4D output (batch, height, width, channels)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs_np = conv_outputs[0].numpy()
        pooled_grads_np = pooled_grads.numpy()
        heatmap = np.dot(conv_outputs_np, pooled_grads_np)
    elif len(conv_shape) == 2:
        # 2D output (batch, features) - create a simple heatmap
        pooled_grads = tf.reduce_mean(grads, axis=0)
        conv_outputs_np = conv_outputs[0].numpy()
        pooled_grads_np = pooled_grads.numpy()
        # Create a simple activation map
        activation = np.abs(conv_outputs_np * pooled_grads_np)
        # Reshape to a square-ish heatmap
        size = int(np.sqrt(len(activation))) or 1
        heatmap = np.resize(activation, (size, size))
    else:
        raise ValueError(f"Unsupported output shape: {conv_shape}")
    
    # ReLU and normalize
    heatmap = np.maximum(heatmap, 0)
    
    # Enhanced normalization
    heatmap = heatmap - heatmap.min()
    max_val = heatmap.max()
    if max_val > 0:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap)
    
    return heatmap.astype(np.float32), conv_outputs.numpy()


def _find_last_conv_layer(model):
    """Find the last convolutional layer in the model."""
    # Try to find Conv2D layers first
    for layer in reversed(model.layers):
        try:
            # Check layer type
            layer_type = type(layer).__name__
            if 'Conv2D' in layer_type or 'conv2d' in layer_type.lower():
                return layer.name
            # Also check if it has 4D output
            if hasattr(layer, 'output_shape'):
                shape = layer.output_shape
                if shape is not None and len(shape) == 4:
                    if 'conv' in layer.name.lower():
                        return layer.name
            # For Keras 3.x compatibility
            if hasattr(layer, 'output') and hasattr(layer.output, 'shape'):
                shape = layer.output.shape
                if shape is not None and len(shape) == 4:
                    if 'conv' in layer.name.lower():
                        return layer.name
        except Exception:
            continue
    
    # Fallback: any 4D output layer
    for layer in reversed(model.layers):
        try:
            if hasattr(layer, 'output_shape'):
                shape = layer.output_shape
                if shape is not None and len(shape) == 4:
                    return layer.name
            if hasattr(layer, 'output') and hasattr(layer.output, 'shape'):
                shape = layer.output.shape
                if shape is not None and len(shape) == 4:
                    return layer.name
        except Exception:
            continue
    
    # Last resort: search in nested model (for transfer learning models)
    for layer in reversed(model.layers):
        try:
            if hasattr(layer, 'layers'):  # This is a nested model (e.g., MobileNetV2)
                nested_layer = _find_last_conv_layer(layer)
                if nested_layer:
                    return nested_layer
        except Exception:
            continue
    
    return None


def extract_precise_bbox(heatmap, original_size, threshold=0.35, min_area=50, 
                         use_morphology=True, gaussian_sigma=1.5):
    """
    Extract precise bounding box from heatmap with advanced image processing.
    
    Args:
        heatmap: normalized heatmap (0-1)
        original_size: (width, height) of original image
        threshold: activation threshold (0-1)
        min_area: minimum region area in pixels
        use_morphology: apply morphological operations
        gaussian_sigma: sigma for Gaussian blur
    
    Returns:
        bbox: (x, y, width, height) or None
        mask: binary mask of detected region
    """
    hmap = np.nan_to_num(heatmap)
    ow, oh = original_size
    
    # Resize heatmap to original size with interpolation
    resized = cv2.resize(hmap, (ow, oh), interpolation=cv2.INTER_CUBIC)
    
    # Adaptive thresholding: use a percentile approach
    thr_val = resized.max() * float(threshold)
    
    # Create initial mask
    mask = (resized >= thr_val).astype('uint8') * 255
    
    # Fallback if mask is empty
    if mask.sum() == 0:
        thr_val = resized.max() * 0.2
        mask = (resized >= thr_val).astype('uint8') * 255
    
    if mask.sum() == 0:
        return None, None
    
    # Apply morphological operations for better region detection
    if use_morphology:
        # Gaussian blur to smooth and connect nearby regions
        mask = cv2.GaussianBlur(mask, (9, 9), gaussian_sigma)
        _, mask = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)
        
        # Morphological closing to fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Morphological opening to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None, mask
    
    # Find largest connected component with area filtering
    largest_contour = None
    largest_area = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area and area > largest_area:
            largest_area = area
            largest_contour = cnt
    
    if largest_contour is None:
        return None, mask
    
    # Get bounding rectangle with some padding
    x, y, w, h = cv2.boundingRect(largest_contour)
    
    # Add padding (5% on each side)
    pad_x = max(1, int(w * 0.05))
    pad_y = max(1, int(h * 0.05))
    
    x = max(0, x - pad_x)
    y = max(0, y - pad_y)
    w = min(ow - x, w + 2 * pad_x)
    h = min(oh - y, h + 2 * pad_y)
    
    return (int(x), int(y), int(w), int(h)), mask


def extract_contour_mask(heatmap, original_size, threshold=0.35, min_area=50):
    """
    Extract precise fracture region as a mask/contour.
    
    Args:
        heatmap: normalized heatmap (0-1)
        original_size: (width, height) of original image
        threshold: activation threshold
        min_area: minimum region area
    
    Returns:
        mask: binary mask of fracture region in original dimensions
        contours: list of contours
    """
    hmap = np.nan_to_num(heatmap)
    ow, oh = original_size
    
    resized = cv2.resize(hmap, (ow, oh), interpolation=cv2.INTER_CUBIC)
    
    # Enhance contrast
    resized = np.power(resized, 1.2)  # Gamma enhancement
    
    thr_val = resized.max() * float(threshold)
    mask = (resized >= thr_val).astype('uint8') * 255
    
    if mask.sum() == 0:
        thr_val = resized.max() * 0.2
        mask = (resized >= thr_val).astype('uint8') * 255
    
    # Advanced morphology
    mask = cv2.GaussianBlur(mask, (7, 7), 1.0)
    _, mask = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
    
    return mask, filtered_contours


def overlay_highlight_on_image(pil_image, bbox=None, mask=None, contours=None, 
                               use_bbox=True, use_mask=True, use_contour=True,
                               alpha=0.3):
    """
    Overlay fracture detection highlights on the image.
    
    Args:
        pil_image: PIL Image
        bbox: bounding box (x, y, w, h) or None
        mask: binary mask or None
        contours: list of contours or None
        use_bbox: draw bounding box
        use_mask: draw semi-transparent mask
        use_contour: draw contour outline
        alpha: transparency for mask overlay (0-1)
    
    Returns:
        PIL Image with highlighting
    """
    img = np.array(pil_image.convert('RGB'))
    img_copy = img.copy()
    
    # Draw semi-transparent mask
    if use_mask and mask is not None:
        mask_resized = cv2.resize(mask, (img.shape[1], img.shape[0]))
        mask_bool = mask_resized > 127
        # Create green overlay
        overlay = img_copy.copy()
        overlay[mask_bool] = [0, 255, 0]  # Green color
        # Blend using weighted addition
        img_copy = cv2.addWeighted(img_copy, 1 - alpha, overlay, alpha, 0)
    
    # Draw contours
    if use_contour and contours:
        for cnt in contours:
            # Smooth the contour for better visualization
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            cv2.drawContours(img_copy, [approx], 0, (0, 255, 0), 3)
    
    # Draw bounding box
    if use_bbox and bbox is not None:
        x, y, w, h = bbox
        # Draw rectangle with gradient effect
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), (255, 0, 0), 3)
        # Add corner markers
        corner_len = min(w, h) // 4
        for (px, py) in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]:
            cv2.circle(img_copy, (px, py), 5, (255, 0, 0), -1)
    
    return Image.fromarray(img_copy.astype('uint8'))


def get_confidence_metrics(heatmap, bbox):
    """
    Calculate confidence metrics for the detection.
    
    Args:
        heatmap: normalized heatmap (0-1)
        bbox: bounding box (x, y, w, h) or None
    
    Returns:
        dict with confidence metrics
    """
    if bbox is None:
        return {
            'mean_activation': 0.0,
            'max_activation': 0.0,
            'coverage': 0.0,
            'confidence_score': 0.0
        }
    
    x, y, w, h = bbox
    region = heatmap[y:y+h, x:x+w]
    
    if region.size == 0:
        return {
            'mean_activation': 0.0,
            'max_activation': 0.0,
            'coverage': 0.0,
            'confidence_score': 0.0
        }
    
    mean_act = float(np.mean(region))
    max_act = float(np.max(region))
    coverage = float(np.sum(heatmap > 0.3) / heatmap.size)
    
    # Composite confidence score
    confidence = (mean_act * 0.4 + max_act * 0.4 + coverage * 0.2) * 100
    
    return {
        'mean_activation': round(mean_act, 4),
        'max_activation': round(max_act, 4),
        'coverage': round(coverage, 4),
        'confidence_score': round(confidence, 2)
    }
