"""
Visualization utilities for fracture detection analysis and debugging.
Includes heatmap visualization, comparison views, and diagnostic tools.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image


def visualize_heatmap(heatmap, original_image=None, cmap='jet', title='Grad-CAM Heatmap'):
    """
    Create a visualizable heatmap.
    
    Args:
        heatmap: 2D numpy array (normalized 0-1)
        original_image: PIL Image or None
        cmap: colormap name
        title: plot title
    
    Returns:
        PIL Image of the heatmap visualization
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
    
    # Normalize heatmap for visualization
    hmap = np.nan_to_num(heatmap)
    hmap = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-8)
    
    im = ax.imshow(hmap, cmap=cmap, alpha=0.8)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Activation Strength')
    
    plt.tight_layout()
    
    # Convert to PIL Image
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    result = Image.fromarray(img_array)
    plt.close(fig)
    
    return result


def create_heatmap_overlay(pil_image, heatmap, alpha=0.5, cmap='jet'):
    """
    Overlay heatmap on original image.
    
    Args:
        pil_image: PIL Image
        heatmap: 2D numpy array (0-1)
        alpha: transparency (0-1)
        cmap: colormap
    
    Returns:
        PIL Image with heatmap overlay
    """
    img_array = np.array(pil_image.convert('RGB'))
    ow, oh = pil_image.size
    
    # Resize heatmap to original size
    hmap = np.nan_to_num(heatmap)
    hmap = cv2.resize(hmap, (ow, oh), interpolation=cv2.INTER_CUBIC)
    
    # Normalize
    hmap = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-8)
    
    # Apply colormap
    colormap = cm.get_cmap(cmap)
    colored = colormap(hmap)[:, :, :3]  # RGB only
    colored = (colored * 255).astype(np.uint8)
    
    # Blend
    if img_array.dtype != np.float32:
        img_array = img_array.astype(np.float32)
    
    blended = (1 - alpha) * img_array + alpha * colored
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    return Image.fromarray(blended)


def create_side_by_side_comparison(original_pil, highlighted_pil, heatmap,
                                   labels=('Original', 'Highlighted', 'Heatmap')):
    """
    Create a side-by-side comparison of original, highlighted, and heatmap.
    
    Args:
        original_pil: PIL Image of original
        highlighted_pil: PIL Image with highlighting
        heatmap: 2D heatmap array
        labels: tuple of three labels
    
    Returns:
        PIL Image of combined visualization
    """
    # Ensure all images are same size
    size = original_pil.size
    highlighted_pil = highlighted_pil.resize(size, Image.Resampling.LANCZOS)
    
    # Create heatmap visualization
    hmap_array = np.nan_to_num(heatmap)
    hmap_array = cv2.resize(hmap_array, size, interpolation=cv2.INTER_CUBIC)
    hmap_array = (hmap_array - hmap_array.min()) / (hmap_array.max() - hmap_array.min() + 1e-8)
    
    # Apply colormap
    hmap_colored = cm.get_cmap('hot')(hmap_array)[:, :, :3]
    hmap_colored = (hmap_colored * 255).astype(np.uint8)
    hmap_pil = Image.fromarray(hmap_colored)
    
    # Create combined image
    total_width = size[0] * 3 + 20  # 20 pixels padding
    max_height = size[1]
    
    combined = Image.new('RGB', (total_width, max_height), color='white')
    
    combined.paste(original_pil, (0, 0))
    combined.paste(highlighted_pil, (size[0] + 10, 0))
    combined.paste(hmap_pil, (size[0] * 2 + 20, 0))
    
    # Add labels (basic text overlay)
    return combined


def create_diagnostic_plot(heatmap, bbox, mask, fracture_prob):
    """
    Create a comprehensive diagnostic plot with multiple views.
    
    Args:
        heatmap: 2D heatmap array
        bbox: bounding box (x, y, w, h) or None
        mask: binary mask or None
        fracture_prob: fracture probability (0-1)
    
    Returns:
        PIL Image with diagnostic visualization
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=100)
    
    hmap = np.nan_to_num(heatmap)
    
    # 1. Heatmap
    im1 = axes[0, 0].imshow(hmap, cmap='hot')
    axes[0, 0].set_title('Activation Heatmap', fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 2. Bounding box on heatmap
    axes[0, 1].imshow(hmap, cmap='hot')
    if bbox is not None:
        x, y, w, h = bbox
        rect = plt.Rectangle((x, y), w, h, linewidth=2, edgecolor='cyan', facecolor='none')
        axes[0, 1].add_patch(rect)
    axes[0, 1].set_title('Detection Region', fontweight='bold')
    axes[0, 1].axis('off')
    
    # 3. Mask
    if mask is not None:
        axes[1, 0].imshow(mask, cmap='gray')
    axes[1, 0].set_title('Segmentation Mask', fontweight='bold')
    axes[1, 0].axis('off')
    
    # 4. Histogram and statistics
    axes[1, 1].hist(hmap.flatten(), bins=50, color='steelblue', alpha=0.7)
    axes[1, 1].axvline(np.mean(hmap), color='red', linestyle='--', label=f'Mean: {np.mean(hmap):.3f}')
    axes[1, 1].axvline(np.max(hmap), color='orange', linestyle='--', label=f'Max: {np.max(hmap):.3f}')
    axes[1, 1].set_title(f'Activation Distribution (Fracture Prob: {fracture_prob:.2%})', fontweight='bold')
    axes[1, 1].set_xlabel('Activation Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    # Convert to PIL
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    result = Image.fromarray(img_array)
    plt.close(fig)
    
    return result


def highlight_multiple_regions(image, mask, num_regions=3, min_area=50):
    """
    Highlight multiple potential fracture regions if detected.
    
    Args:
        image: PIL Image
        mask: binary fracture mask
        num_regions: maximum number of regions to highlight
        min_area: minimum region area in pixels
    
    Returns:
        PIL Image with highlighted regions
        list of regions (contours)
    """
    img_array = np.array(image.convert('RGB'))
    
    # Resize mask to image size
    mask_resized = cv2.resize(mask, (image.size[0], image.size[1]))
    
    # Find contours
    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter by area and sort by area
    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            valid_contours.append((area, cnt))
    
    valid_contours = sorted(valid_contours, key=lambda x: x[0], reverse=True)[:num_regions]
    
    # Draw contours with different colors
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for idx, (area, cnt) in enumerate(valid_contours):
        color = colors[idx % len(colors)]
        eps = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        cv2.drawContours(img_array, [approx], 0, color, 2)
        
        # Add region number
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(img_array, f"Region {idx+1}", (cx-20, cy),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return Image.fromarray(img_array), valid_contours
