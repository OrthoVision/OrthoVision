import tensorflow as tf
import numpy as np
import cv2


def _find_last_conv_layer(model):
    # prefer layers with 4D outputs and 'conv' in name, fallback to any 4D
    for layer in reversed(model.layers):
        try:
            if len(layer.output_shape) == 4 and 'conv' in layer.name.lower():
                return layer.name
        except Exception:
            continue
    for layer in reversed(model.layers):
        try:
            if len(layer.output_shape) == 4:
                return layer.name
        except Exception:
            continue
    return None


def generate_gradcam(model, image, last_conv_layer=None):
    """Generate a normalized 2D Grad-CAM heatmap (numpy float32 0-1).

    Args:
        model: keras model
        image: preprocessed image batch (1,H,W,3) tf or numpy
        last_conv_layer: optional layer name. If None the function will try to find one.

    Returns:
        heatmap: 2D numpy array resized to conv feature map size (not original image size).
    """
    if last_conv_layer is None:
        last_conv_layer = _find_last_conv_layer(model)

    if last_conv_layer is None:
        raise ValueError("Could not find a 4D conv layer in the model to compute Grad-CAM.")

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer).output, model.output]
    )

    image_tensor = tf.convert_to_tensor(image)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        # assume binary output in predictions[...,0]
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradients are None. Check that the model and loss are compatible.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # channels

    conv_outputs = conv_outputs[0].numpy()  # HxWxC
    pooled_grads = pooled_grads.numpy()     # C

    # Weighted sum of channels
    heatmap = np.dot(conv_outputs, pooled_grads)

    # Relu and normalize
    heatmap = np.maximum(heatmap, 0)
    max_val = np.max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap)

    return heatmap.astype(np.float32)


def heatmap_to_bbox(heatmap, original_size, threshold=0.4, min_area=100, use_percentile=False):
    """Convert normalized heatmap to bbox in original image coordinates.

    threshold: if use_percentile=False, it's fraction of max (0-1). If use_percentile=True,
    it's the percentile (0-100) used to threshold (e.g. 90 means top 10%% activations).
    """
    hmap = np.nan_to_num(heatmap)
    ow, oh = original_size  # PIL gives (width, height)

    # Resize heatmap to original image size (width, height)
    resized = cv2.resize(hmap, (ow, oh), interpolation=cv2.INTER_LINEAR)

    # Determine threshold value
    if use_percentile:
        # threshold is percentile (e.g. 90 -> keep values >= 90th percentile)
        perc = np.percentile(resized, threshold)
        thr_val = perc
    else:
        thr_val = resized.max() * float(threshold)

    # Create mask and smooth it
    mask = (resized >= thr_val).astype('uint8') * 255
    if mask.sum() == 0:
        # fallback: lower threshold
        mask = (resized >= (resized.max() * (float(threshold) * 0.5))).astype('uint8') * 255
        if mask.sum() == 0:
            return None

    # Apply Gaussian blur to connect regions
    mask = cv2.GaussianBlur(mask, (11, 11), 0)
    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)

    # Morphological closing to fill holes
    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Pick largest contour above min_area
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        return (int(x), int(y), int(w), int(h))

    return None


def overlay_box_on_image(pil_image, bbox, color=(255, 0, 0), thickness=3):
    if bbox is None:
        return pil_image

    import numpy as np
    from PIL import Image

    img = np.array(pil_image.convert('RGB'))
    # cv2 expects BGR
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    x, y, w, h = bbox
    bgr_color = (int(color[2]), int(color[1]), int(color[0]))
    cv2.rectangle(img_bgr, (x, y), (x + w, y + h), bgr_color, thickness)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)
