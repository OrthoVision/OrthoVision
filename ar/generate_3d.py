#!/usr/bin/env python
"""
Generate a 3D bone model from X-ray images using:
1. Anatomical bone templates (realistic, fast) - DEFAULT
2. Depth-based reconstruction (works with any image)

Usage: python generate_3d.py --input input_image --output output.glb [options]
"""
import sys
import os
import argparse
import json

try:
    import cv2
    import numpy as np
    import torch
    import open3d as o3d
    from PIL import Image
    import torch.nn as nn

    # Support running both as a script (`python ar/generate_3d.py`) and as a module
    # (`python -m ar.generate_3d` or `import ar.generate_3d`).
    try:
        from .bone_templates import create_full_leg_with_overlay  # type: ignore
        from .bone_templates import apply_clean_material_with_fracture  # type: ignore
    except Exception:
        from bone_templates import create_full_leg_with_overlay
        from bone_templates import apply_clean_material_with_fracture
except ImportError as e:
    msg = (
        f"Missing required package: {e}\n"
        "Install with: python -m pip install opencv-python numpy torch open3d pillow"
    )
    print(msg)
    if __name__ == '__main__':
        sys.exit(1)
    raise


def build_unet(in_ch=3, out_ch=1, features=[32,64,128]):
    # Minimal UNet-like network for optional segmentation (very small)
    class DoubleConv(nn.Module):
        def __init__(self, in_c, out_c):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
            )
        def forward(self,x):
            return self.net(x)

    class UNetSmall(nn.Module):
        def __init__(self):
            super().__init__()
            self.downs = nn.ModuleList()
            self.ups = nn.ModuleList()
            ch = in_ch
            for f in features:
                self.downs.append(DoubleConv(ch, f))
                ch = f
            for f in reversed(features):
                self.ups.append(DoubleConv(ch+f, f))
                ch = f
            self.pool = nn.MaxPool2d(2)
            self.final = nn.Conv2d(ch, out_ch, 1)
        def forward(self,x):
            skips=[]
            for down in self.downs:
                x = down(x)
                skips.append(x)
                x = self.pool(x)
            for i,up in enumerate(self.ups):
                x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
                skip = skips[-(i+1)]
                x = torch.cat([x, skip], dim=1)
                x = up(x)
            return torch.sigmoid(self.final(x))
    return UNetSmall()


# -----------------------------
# Core functions (kept from previous implementation)
# -----------------------------

def midas_depth(img):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).to(device).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        transform = transforms.small_transform
    except Exception as e:
        print("[generate_3d] Failed to load MiDaS:", e)
        raise

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    transformed = transform(img_rgb)
    if isinstance(transformed, dict):
        val = transformed.get('image') if 'image' in transformed else next(iter(transformed.values()))
    else:
        val = transformed

    if isinstance(val, np.ndarray):
        if val.ndim == 3 and val.shape[2] in (1, 3):
            arr = val.astype(np.float32)
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        else:
            tensor = torch.from_numpy(val).unsqueeze(0).to(device)
    elif isinstance(val, torch.Tensor):
        tensor = val.to(device)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
    else:
        raise RuntimeError(f"Unexpected transform output type: {type(val)}")

    with torch.no_grad():
        prediction = midas(tensor)
        if prediction.ndim == 3:
            pred = prediction.unsqueeze(1)
        elif prediction.ndim == 4:
            pred = prediction
        else:
            raise RuntimeError(f"Unexpected prediction shape: {prediction.shape}")

        prediction_resized = torch.nn.functional.interpolate(
            pred,
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

    depth = (prediction_resized - prediction_resized.min()) / (prediction_resized.max() - prediction_resized.min() + 1e-9)
    return depth


def extract_bone_mask_classical(image, blur=7, min_area=500, aggressive=True):
    """
    Enhanced bone extraction for X-ray images.
    Uses adaptive thresholding and better morphological operations.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Strong contrast enhancement for X-rays
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # For X-rays, bones are typically brighter
    # Use adaptive thresholding for better bone detection
    if aggressive:
        # Invert if needed (some X-rays have dark bones)
        mean_val = np.mean(enhanced)
        if mean_val < 128:
            enhanced = cv2.bitwise_not(enhanced)
        
        # Multiple threshold approaches and combine
        _, th1 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th2 = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 21, 2)
        
        # Combine both thresholds
        combined = cv2.bitwise_and(th1, th2)
    else:
        _, combined = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Aggressive morphological operations to clean up and fill bone regions
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blur, blur))
    
    # Remove noise
    opened = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Fill holes and connect bone regions
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    # Find largest connected component (the bone)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(closed)
    
    if contours:
        # Sort by area and get largest contours (might be multiple bones)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours[:3]:  # Take up to 3 largest regions
            area = cv2.contourArea(cnt)
            if area >= min_area:
                # Create convex hull for smoother bone outline
                hull = cv2.convexHull(cnt)
                cv2.drawContours(mask, [hull], -1, 255, thickness=cv2.FILLED)
    
    # Final cleanup
    kernel_final = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_final, iterations=2)
    
    # Fill any remaining holes
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
    
    return mask


def extract_bone_mask_unet(image, model, device, input_size=None):
    # run small UNet on the image; model expects float32 [B,C,H,W] in 0..1
    h, w = image.shape[:2]
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if input_size is None:
        # use original size
        inp = img_rgb.astype(np.float32) / 255.0
        tensor = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
    else:
        inp = cv2.resize(img_rgb, input_size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        tensor = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        out = out.squeeze().cpu().numpy()
        if input_size is not None:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (out > 0.5).astype(np.uint8) * 255
    return mask


def crop_to_mask(image, depth, mask, pad=10):
    h, w = mask.shape
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return image, depth, mask, (0, 0, w, h)
    x1, x2 = max(xs.min() - pad, 0), min(xs.max() + pad, w)
    y1, y2 = max(ys.min() - pad, 0), min(ys.max() + pad, h)
    return image[y1:y2, x1:x2], depth[y1:y2, x1:x2], mask[y1:y2, x1:x2], (x1, y1, x2, y2)


def depth_to_mesh(image, depth, out_path, scale=2.0, mask=None, debug_dir=None, bilateral_d=9, poisson_depth=9, smooth_iters=3, fracture_regions=None):
    """
    Enhanced mesh generation with better bone structure and fracture highlighting.
    
    Args:
        fracture_regions: Optional list of (x, y, w, h) bounding boxes for detected fractures
    """
    print(f"[depth_to_mesh] Starting mesh generation...", flush=True)
    print(f"[depth_to_mesh] Image shape: {image.shape}, Depth shape: {depth.shape}", flush=True)
    print(f"[depth_to_mesh] Output: {out_path}", flush=True)
    
    h, w = depth.shape
    
    # Enhanced depth processing for bone structure
    depth_uint8 = (depth * 255).astype(np.uint8)
    depth_d = cv2.bilateralFilter(depth_uint8, d=bilateral_d, sigmaColor=75, sigmaSpace=75)
    depth = depth_d.astype(np.float32) / 255.0
    
    # Apply mask to depth if available (focus on bone only)
    if mask is not None:
        mask_normalized = (mask > 0).astype(np.float32)
        depth = depth * mask_normalized
    
    # Enhance depth for bone structure
    depth = np.power(depth, 0.8)  # Emphasize depth variations in bone

    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, "depth.png"), (depth * 255).astype(np.uint8))
        if mask is not None:
            cv2.imwrite(os.path.join(debug_dir, "mask.png"), mask)
        cv2.imwrite(os.path.join(debug_dir, "grad.png"), np.clip(grad * 255.0 / (grad.max() + 1e-9), 0, 255).astype(np.uint8))

    u, v = np.meshgrid(np.arange(w), np.arange(h))
    cx, cy = w / 2.0, h / 2.0
    fx = fy = max(w, h) * 1.2  # Slightly wider field of view for better bone perspective
    Z = depth * scale
    X = (u - cx) / fx * Z
    Y = (v - cy) / fy * Z
    pts = np.stack([X.flatten(), -Y.flatten(), -Z.flatten()], axis=1)

    colors = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    colors = colors.reshape(-1, 3)

    if mask is not None:
        mask_flat = (mask.flatten() > 0)
        if mask_flat.sum() >= 200:
            pts = pts[mask_flat]
            colors = colors[mask_flat]
            grad_flat = grad.flatten()[mask_flat]
        else:
            print("[generate_3d] Mask too small, using full image")
            grad_flat = grad.flatten()
    else:
        grad_flat = grad.flatten()

    pcd = o3d.geometry.PointCloud()
    if len(pts) == 0:
        raise RuntimeError("No points available to build point cloud")
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Adaptive voxel downsampling for bone detail
    voxel_size = max(0.5, min(w, h) / 512.0)
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=5.0, max_nn=30))

    # Higher quality Poisson reconstruction for bone structure
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=poisson_depth)
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox)

    try:
        # Keep more detail for bone structure
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=30000)
    except Exception:
        pass
    try:
        # More smoothing for realistic bone surface
        mesh = mesh.filter_smooth_simple(number_of_iterations=smooth_iters)
    except Exception:
        pass
    mesh.compute_vertex_normals()

    # Bone-like color (calcium/ivory)
    base_color = np.array([0.96, 0.94, 0.88])
    colors_v = np.tile(base_color, (np.asarray(mesh.vertices).shape[0], 1))

    verts = np.asarray(mesh.vertices)
    if verts.size > 0:
        Xv = verts[:, 0]
        Yv = -verts[:, 1]
        Zv = -verts[:, 2]
        Zv[Zv == 0] = 1e-6
        uv_u = (Xv * fx / Zv) + cx
        uv_v = (Yv * fy / Zv) + cy
        uv_u = np.clip(np.round(uv_u).astype(int), 0, w - 1)
        uv_v = np.clip(np.round(uv_v).astype(int), 0, h - 1)
        idx = uv_v * w + uv_u
        grad_map_flat = grad.flatten()
        grads_at_verts = grad_map_flat[idx]
        
        # Highlight high-gradient regions (fractures, edges)
        thr = np.percentile(grads_at_verts, 90) if grads_at_verts.size > 0 else 1e9
        seam_mask = grads_at_verts > max(0.03, thr * 0.3)
        
        # Red highlighting for fracture regions
        colors_v[seam_mask] = np.array([0.95, 0.15, 0.15])
        
        # If specific fracture regions provided, highlight them more aggressively
        if fracture_regions is not None:
            for (fx_x, fx_y, fx_w, fx_h) in fracture_regions:
                # Check which vertices fall in fracture bbox
                in_fracture = (uv_u >= fx_x) & (uv_u < fx_x + fx_w) & \
                             (uv_v >= fx_y) & (uv_v < fx_y + fx_h)
                # Bright red for confirmed fracture regions
                colors_v[in_fracture] = np.array([1.0, 0.0, 0.0])
        
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors_v)

    if debug_dir:
        try:
            o3d.io.write_point_cloud(os.path.join(debug_dir, "debug.ply"), pcd)
            o3d.io.write_triangle_mesh(os.path.join(debug_dir, "debug_mesh.ply"), mesh)
        except Exception:
            pass

    print(f"[depth_to_mesh] Writing mesh to: {out_path}", flush=True)
    o3d.io.write_triangle_mesh(out_path, mesh, write_triangle_uvs=True)
    print(f"[depth_to_mesh] SUCCESS: 3D bone model saved with {len(verts)} vertices", flush=True)


def generate_template_bone(image, out_path, bone_type='foot', fracture_regions=None, scale=2.0, debug_dir=None):
    """
    Generate 3D full leg bone model with clean material and fracture highlighting.

    Args:
        image: Input image (used only for fracture region mapping)
        out_path: Output GLB file path
        bone_type: 'foot' (ignores this - always uses full leg), for compatibility
        fracture_regions: List of (x, y, w, h) fracture bounding boxes in pixel coordinates
        scale: Model scale factor
        debug_dir: Optional directory for debug output
    """
    print("[template_bone] Generating FULL LEG bone model with clean material...", flush=True)
    print(f"[template_bone] Image size: {image.shape}, Generating 3D bones...", flush=True)
    
    # Use first fracture region if available
    fracture_region = None
    if fracture_regions and len(fracture_regions) > 0:
        fracture_region = fracture_regions[0]  # (x, y, w, h) in pixels
        print(f"[template_bone] Fracture region (pixels): {fracture_region}", flush=True)
        print(f"[template_bone] Will highlight fracture area in RED", flush=True)
    
    # Create full leg bones with clean material and fracture highlight
    mesh = create_full_leg_with_overlay(
        image=image,
        fracture_region=fracture_region,
        scale=scale
    )
    
    print(f"[template_bone] Full leg model created with {len(np.asarray(mesh.vertices))} vertices", flush=True)
    
    # Center and orient the model
    mesh.translate(-mesh.get_center())
    mesh.compute_vertex_normals()
    
    # Save debug files if requested
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        try:
            debug_path = os.path.join(debug_dir, "full_leg_model.ply")
            o3d.io.write_triangle_mesh(debug_path, mesh)
            print(f"[template_bone] Debug model saved to: {debug_path}", flush=True)
        except Exception as e:
            print(f"[template_bone] Debug save failed: {e}", flush=True)
    
    # Save final model
    print(f"[template_bone] Writing final model to: {out_path}", flush=True)
    o3d.io.write_triangle_mesh(out_path, mesh, write_triangle_uvs=True, write_vertex_colors=True)
    print("[template_bone] SUCCESS: Full leg model with clean material saved!", flush=True)
    
    return mesh


def generate_from_base_mesh(image, out_path, base_mesh_path, fracture_regions=None, scale=1.0, debug_dir=None):
    """Load an existing mesh (STL/OBJ/PLY/GLB/GLTF) and apply clean bone material + fracture highlight."""
    print(f"[base_mesh] Loading base mesh: {base_mesh_path}", flush=True)
    mesh = o3d.io.read_triangle_mesh(base_mesh_path)
    if mesh is None or mesh.is_empty():
        raise RuntimeError(f"Failed to read mesh or mesh is empty: {base_mesh_path}")

    # Normalize pose/scale a bit and center it
    mesh.compute_vertex_normals()
    mesh.translate(-mesh.get_center())
    if scale and float(scale) != 1.0:
        mesh.scale(float(scale), center=(0.0, 0.0, 0.0))

    fracture_region = None
    if fracture_regions and len(fracture_regions) > 0:
        fracture_region = fracture_regions[0]
        print(f"[base_mesh] Fracture region (pixels): {fracture_region}", flush=True)

    mesh = apply_clean_material_with_fracture(
        mesh,
        image_shape=None if image is None else image.shape[:2],
        fracture_region=fracture_region,
        scale=scale,
    )
    mesh.compute_vertex_normals()

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        try:
            debug_path = os.path.join(debug_dir, "base_mesh_colored.ply")
            o3d.io.write_triangle_mesh(debug_path, mesh)
            print(f"[base_mesh] Debug mesh saved to: {debug_path}", flush=True)
        except Exception as e:
            print(f"[base_mesh] Debug save failed: {e}", flush=True)

    print(f"[base_mesh] Writing final model to: {out_path}", flush=True)
    o3d.io.write_triangle_mesh(out_path, mesh, write_triangle_uvs=True, write_vertex_colors=True)
    print("[base_mesh] SUCCESS: Mesh saved with clean material + fracture highlight!", flush=True)
    return mesh


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', '-i', required=True)
    p.add_argument('--output', '-o', required=True)
    p.add_argument('--use-template', action='store_true', default=True, help='Use anatomical bone templates (default, recommended)')
    p.add_argument('--use-depth', action='store_true', help='Use depth-based reconstruction instead of templates')
    p.add_argument('--bone-type', default='foot', choices=['foot', 'ankle', 'hand', 'wrist', 'generic'], help='Type of bone for template')
    p.add_argument('--use-seg', action='store_true', help='Use UNet segmentation if weights available')
    p.add_argument('--seg-weights', default=os.path.join(os.path.dirname(__file__), 'segmentation', 'bone_unet.pth'))
    p.add_argument('--blur', type=int, default=7)
    p.add_argument('--min-area', type=int, default=500)
    p.add_argument('--bilateral-d', type=int, default=9)
    p.add_argument('--poisson-depth', type=int, default=8)
    p.add_argument('--smooth-iters', type=int, default=2)
    p.add_argument('--debug-dir', default=None)
    p.add_argument('--fracture-regions', default=None, help='JSON list of fracture bounding boxes [[x,y,w,h],...]')
    p.add_argument('--base-mesh', default=None, help='Path to an existing 3D mesh (stl/obj/ply/glb/gltf) to color and export')
    p.add_argument('--base-mesh-scale', type=float, default=1.0, help='Scale factor applied to --base-mesh before export')
    return p.parse_args()


if __name__ == '__main__':
    print("[generate_3d] Script started", flush=True)
    args = parse_args()
    inp = args.input
    outp = args.output
    print(f"[generate_3d] Input: {inp}", flush=True)
    print(f"[generate_3d] Output: {outp}", flush=True)

    if not os.path.exists(inp):
        print("Input not found:", inp)
        sys.exit(1)

    img = cv2.imread(inp)
    if img is None:
        print("Failed to load image:", inp)
        sys.exit(1)

    print(f"[generate_3d] Image loaded: {img.shape}", flush=True)

    # Parse fracture regions if provided
    fracture_regions = None
    if args.fracture_regions:
        try:
            fracture_regions = json.loads(args.fracture_regions)
            print(f"[generate_3d] Loaded {len(fracture_regions)} fracture region(s) for highlighting", flush=True)
        except Exception as e:
            print(f"[generate_3d] Warning: Failed to parse fracture regions: {e}", flush=True)

    # Choose generation method
    use_template = not args.use_depth  # Default to template unless --use-depth specified

    # If a base mesh is provided, use it (this is how to get an "exact" model
    # when you already have a high-detail anatomical mesh file).
    if args.base_mesh:
        try:
            generate_from_base_mesh(
                img,
                outp,
                base_mesh_path=args.base_mesh,
                fracture_regions=fracture_regions,
                scale=args.base_mesh_scale,
                debug_dir=args.debug_dir,
            )
        except Exception as e:
            print(f"[generate_3d] ERROR in base-mesh overlay: {e}", flush=True)
            import traceback
            traceback.print_exc()
            sys.exit(1)
        print(f"[generate_3d] SUCCESS: 3D bone model saved to: {outp}", flush=True)
        sys.exit(0)
    
    if use_template:
        print(f"[generate_3d] Using ANATOMICAL TEMPLATE mode for {args.bone_type}", flush=True)
        debug_dir = args.debug_dir
        
        try:
            generate_template_bone(
                img, 
                outp, 
                bone_type=args.bone_type,
                fracture_regions=fracture_regions,
                scale=2.0,
                debug_dir=debug_dir
            )
        except Exception as e:
            print(f"[generate_3d] ERROR in template generation: {e}", flush=True)
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        print(f"[generate_3d] Using DEPTH-BASED reconstruction mode", flush=True)
        print(f"[generate_3d] Starting depth estimation with MiDaS...", flush=True)
        
        try:
            depth = midas_depth(img)
            print(f"[generate_3d] Depth map generated: {depth.shape}, range [{depth.min():.3f}, {depth.max():.3f}]", flush=True)
        except Exception as e:
            print(f"[generate_3d] ERROR during depth estimation: {e}", flush=True)
            import traceback
            traceback.print_exc()
            sys.exit(1)

        mask = None
        if args.use_seg:
            weights = args.seg_weights
            if os.path.exists(weights):
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                model = build_unet()
                try:
                    state = torch.load(weights, map_location=device)
                    model.load_state_dict(state)
                    model.to(device).eval()
                    print(f"[generate_3d] Loaded segmentation weights: {weights}")
                    mask = extract_bone_mask_unet(img, model, device)
                except Exception as e:
                    print("[generate_3d] Failed to run UNet segmentation, falling back to classical mask:", e)
                    mask = extract_bone_mask_classical(img, blur=args.blur, min_area=args.min_area, aggressive=True)
            else:
                print("[generate_3d] Segmentation weights not found, using enhanced classical mask")
                mask = extract_bone_mask_classical(img, blur=args.blur, min_area=args.min_area, aggressive=True)
        else:
            print("[generate_3d] Using enhanced bone extraction for X-ray", flush=True)
            mask = extract_bone_mask_classical(img, blur=args.blur, min_area=args.min_area, aggressive=True)

        print(f"[generate_3d] Bone mask coverage: {np.sum(mask > 0) / mask.size * 100:.1f}%", flush=True)

        if mask is not None and mask.sum() > 0:
            img_c, depth_c, mask_c, bbox = crop_to_mask(img, depth, mask, pad=20)
            print(f"[generate_3d] Cropped to bone region: {bbox}", flush=True)
            debug_dir = args.debug_dir
            try:
                depth_to_mesh(img_c, depth_c, outp, scale=2.0, mask=mask_c, debug_dir=debug_dir, 
                             bilateral_d=args.bilateral_d, poisson_depth=args.poisson_depth, 
                             smooth_iters=args.smooth_iters, fracture_regions=fracture_regions)
            except Exception as e:
                print("[generate_3d] Mesh generation on cropped image failed, trying full image:", e, flush=True)
                depth_to_mesh(img, depth, outp, scale=2.0, mask=mask, debug_dir=debug_dir, 
                             bilateral_d=args.bilateral_d, poisson_depth=args.poisson_depth, 
                             smooth_iters=args.smooth_iters, fracture_regions=fracture_regions)
        else:
            print("[generate_3d] Warning: No bone mask found, generating 3D from full image", flush=True)
            depth_to_mesh(img, depth, outp, scale=2.0, mask=None, 
                         debug_dir=args.debug_dir, 
                         bilateral_d=args.bilateral_d, poisson_depth=args.poisson_depth, 
                         smooth_iters=args.smooth_iters, fracture_regions=fracture_regions)

    print(f"[generate_3d] SUCCESS: 3D bone model saved to: {outp}", flush=True)
