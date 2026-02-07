"""
Test and tuning script for fracture detection system.
Run this to validate your setup and experiment with parameters.
"""

import os
import sys
import numpy as np
from PIL import Image
import tensorflow as tf
import argparse

# Add utils to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))

from preprocessing import preprocess_image
from fracture_detection import (
    generate_enhanced_gradcam,
    extract_precise_bbox,
    extract_contour_mask,
    overlay_highlight_on_image,
    get_confidence_metrics
)


def test_detection(image_path, model_path, threshold=0.35, min_area=50, output_dir="test_output"):
    """
    Test fracture detection on a single image.
    
    Args:
        image_path: Path to X-ray image
        model_path: Path to trained model
        threshold: Detection threshold (0-1)
        min_area: Minimum region area
        output_dir: Where to save results
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Fracture Detection Test")
    print(f"{'='*60}")
    print(f"Image: {image_path}")
    print(f"Model: {model_path}")
    print(f"Threshold: {threshold}")
    print(f"Min Area: {min_area} pixels")
    
    # Check if files exist
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return False
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return False
    
    try:
        # Load image
        print("\n1️⃣  Loading image...")
        image = Image.open(image_path).convert('RGB')
        print(f"   ✓ Image loaded: {image.size}")
        
        # Preprocess
        print("2️⃣  Preprocessing image...")
        processed = preprocess_image(image)
        print(f"   ✓ Preprocessed shape: {processed.shape}")
        
        # Load model
        print("3️⃣  Loading model...")
        model = tf.keras.models.load_model(model_path)
        print(f"   ✓ Model loaded successfully")
        
        # Predict
        print("4️⃣  Running inference...")
        prediction = model.predict(processed, verbose=0)[0][0]
        fracture_prob = 1.0 - prediction
        print(f"   ✓ Prediction: {prediction:.4f}")
        print(f"   ✓ Fracture Probability: {fracture_prob:.2%}")
        
        if fracture_prob > 0.5:
            print(f"   ✓ Classification: FRACTURE DETECTED")
        else:
            print(f"   ✓ Classification: NO FRACTURE")
        
        # Generate Grad-CAM
        print("5️⃣  Generating Grad-CAM heatmap...")
        last_conv = None
        for layer in reversed(model.layers):
            try:
                if len(layer.output_shape) == 4:
                    last_conv = layer.name
                    break
            except Exception:
                continue
        
        heatmap, _ = generate_enhanced_gradcam(model, processed, last_conv_layer=last_conv)
        print(f"   ✓ Heatmap shape: {heatmap.shape}")
        print(f"   ✓ Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
        
        # Extract bounding box
        print("6️⃣  Extracting fracture region...")
        bbox, mask = extract_precise_bbox(
            heatmap,
            original_size=image.size,
            threshold=threshold,
            min_area=min_area,
            use_morphology=True,
            gaussian_sigma=1.5
        )
        
        if bbox is not None:
            x, y, w, h = bbox
            print(f"   ✓ Bbox found: x={x}, y={y}, w={w}, h={h}")
            print(f"   ✓ Area: {w*h} pixels")
            print(f"   ✓ Relative position: ({(x+w/2)/image.size[0]:.1%}, {(y+h/2)/image.size[1]:.1%})")
        else:
            print(f"   ⚠️  No bbox found - threshold may be too high")
        
        # Extract contours
        print("7️⃣  Extracting contours...")
        mask_full, contours = extract_contour_mask(
            heatmap,
            original_size=image.size,
            threshold=threshold,
            min_area=min_area
        )
        print(f"   ✓ Found {len(contours)} contour(s)")
        
        # Get metrics
        print("8️⃣  Computing confidence metrics...")
        metrics = get_confidence_metrics(heatmap, bbox)
        print(f"   ✓ Mean Activation: {metrics['mean_activation']:.4f}")
        print(f"   ✓ Max Activation: {metrics['max_activation']:.4f}")
        print(f"   ✓ Coverage: {metrics['coverage']:.2%}")
        print(f"   ✓ Confidence Score: {metrics['confidence_score']:.2f}/100")
        
        # Create highlighted image
        print("9️⃣  Creating highlighted image...")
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
        print(f"   ✓ Highlighted image created")
        
        # Save results
        print("🔟 Saving results...")
        img_name = os.path.splitext(os.path.basename(image_path))[0]
        
        highlighted_path = os.path.join(output_dir, f"{img_name}_highlighted.jpg")
        highlighted_img.save(highlighted_path)
        print(f"   ✓ Saved: {highlighted_path}")
        
        image.save(os.path.join(output_dir, f"{img_name}_original.jpg"))
        
        # Save metrics
        metrics_path = os.path.join(output_dir, f"{img_name}_metrics.txt")
        with open(metrics_path, 'w') as f:
            f.write(f"Fracture Detection Results\n")
            f.write(f"{'='*40}\n")
            f.write(f"Image: {image_path}\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"\nPrediction Results:\n")
            f.write(f"  Raw output: {prediction:.4f}\n")
            f.write(f"  Fracture probability: {fracture_prob:.2%}\n")
            f.write(f"  Classification: {'FRACTURE' if fracture_prob > 0.5 else 'NORMAL'}\n")
            f.write(f"\nDetection Parameters:\n")
            f.write(f"  Threshold: {threshold}\n")
            f.write(f"  Min Area: {min_area}\n")
            f.write(f"\nConfidence Metrics:\n")
            f.write(f"  Mean Activation: {metrics['mean_activation']:.4f}\n")
            f.write(f"  Max Activation: {metrics['max_activation']:.4f}\n")
            f.write(f"  Coverage: {metrics['coverage']:.2%}\n")
            f.write(f"  Confidence Score: {metrics['confidence_score']:.2f}/100\n")
            
            if bbox:
                f.write(f"\nBounding Box:\n")
                x, y, w, h = bbox
                f.write(f"  X: {x}, Y: {y}\n")
                f.write(f"  Width: {w}, Height: {h}\n")
                f.write(f"  Area: {w*h} pixels\n")
            else:
                f.write(f"\nBounding Box: None\n")
            
            f.write(f"\nContours Found: {len(contours)}\n")
        
        print(f"   ✓ Saved: {metrics_path}")
        
        print(f"\n{'='*60}")
        print(f"✅ Test completed successfully!")
        print(f"Results saved to: {output_dir}")
        print(f"{'='*60}\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def batch_test(image_dir, model_path, threshold=0.35, min_area=50, output_dir="test_output"):
    """Test detection on all images in a directory."""
    print(f"\nBatch Testing Mode")
    print(f"Image Directory: {image_dir}")
    
    if not os.path.exists(image_dir):
        print(f"❌ Directory not found: {image_dir}")
        return
    
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"❌ No image files found in {image_dir}")
        return
    
    print(f"Found {len(image_files)} images to test\n")
    
    results = []
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        batch_output = os.path.join(output_dir, "batch_results")
        
        success = test_detection(img_path, model_path, threshold, min_area, batch_output)
        results.append((img_file, success))
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Batch Test Summary")
    print(f"{'='*60}")
    successful = sum(1 for _, s in results if s)
    print(f"Total: {len(results)} | Successful: {successful} | Failed: {len(results) - successful}")
    print(f"{'='*60}\n")


def parameter_tuning_test(image_path, model_path, output_dir="test_output"):
    """Test different parameter combinations."""
    print(f"\nParameter Tuning Mode")
    print(f"Testing multiple threshold and min_area combinations...\n")
    
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45]
    min_areas = [25, 50, 75, 100]
    
    results = []
    
    for threshold in thresholds:
        for min_area in min_areas:
            print(f"Testing: threshold={threshold}, min_area={min_area}")
            try:
                image = Image.open(image_path).convert('RGB')
                processed = preprocess_image(image)
                model = tf.keras.models.load_model(model_path)
                
                prediction = model.predict(processed, verbose=0)[0][0]
                
                last_conv = None
                for layer in reversed(model.layers):
                    try:
                        if len(layer.output_shape) == 4:
                            last_conv = layer.name
                            break
                    except Exception:
                        continue
                
                heatmap, _ = generate_enhanced_gradcam(model, processed, last_conv_layer=last_conv)
                bbox, _ = extract_precise_bbox(heatmap, image.size, threshold=threshold, min_area=min_area)
                metrics = get_confidence_metrics(heatmap, bbox)
                
                results.append({
                    'threshold': threshold,
                    'min_area': min_area,
                    'bbox_found': bbox is not None,
                    'confidence': metrics['confidence_score']
                })
                
                status = "✓" if bbox is not None else "✗"
                print(f"  {status} Bbox found: {bbox is not None}, Confidence: {metrics['confidence_score']:.2f}")
                
            except Exception as e:
                print(f"  ❌ Error: {str(e)}")
    
    # Print summary table
    print(f"\n{'='*60}")
    print(f"Parameter Tuning Results Summary")
    print(f"{'='*60}")
    print(f"{'Threshold':<12} {'Min Area':<12} {'Bbox Found':<15} {'Confidence':<12}")
    print(f"{'-'*60}")
    for r in results:
        print(f"{r['threshold']:<12} {r['min_area']:<12} {'Yes' if r['bbox_found'] else 'No':<15} {r['confidence']:<12.2f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test fracture detection system")
    parser.add_argument("--image", help="Image path for testing")
    parser.add_argument("--model", default="models/fracture_model.h5", help="Model path")
    parser.add_argument("--threshold", type=float, default=0.35, help="Detection threshold")
    parser.add_argument("--min-area", type=int, default=50, help="Minimum region area")
    parser.add_argument("--output", default="test_output", help="Output directory")
    parser.add_argument("--batch", help="Batch test on directory")
    parser.add_argument("--tune", action="store_true", help="Parameter tuning mode")
    
    args = parser.parse_args()
    
    if args.tune and args.image:
        parameter_tuning_test(args.image, args.model, args.output)
    elif args.batch:
        batch_test(args.batch, args.model, args.threshold, args.min_area, args.output)
    elif args.image:
        test_detection(args.image, args.model, args.threshold, args.min_area, args.output)
    else:
        print("PyAutomate Fracture Detection Tester")
        print("\nUsage:")
        print("  Single image test:")
        print("    python test_detection.py --image path/to/image.jpg")
        print("\n  With parameters:")
        print("    python test_detection.py --image path/to/image.jpg --threshold 0.30 --min-area 50")
        print("\n  Batch test:")
        print("    python test_detection.py --batch path/to/images/")
        print("\n  Parameter tuning:")
        print("    python test_detection.py --image path/to/image.jpg --tune")
        print("\nOptions:")
        print("  --model: Path to model (default: models/fracture_model.h5)")
        print("  --output: Output directory (default: test_output)")
