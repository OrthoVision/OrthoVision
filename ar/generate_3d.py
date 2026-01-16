#!/usr/bin/env python
"""
Generate a rough 3D model (GLB) from a single 2D image using MiDaS monocular depth and Open3D Poisson reconstruction.
Improvements: optional UNet segmentation, crop to bone bounding box, denoise depth, Laplacian smoothing, fracture seam coloring.
Usage: python generate_3d.py --input input_image --output output.glb [options]
"""
import sys
import os
import argparse

try:
    import cv2
    import numpy as np
    import torch
    import open3d as o3d
    from PIL import Image
    import torch.nn as nn
except Exception as e:
    print("Missing dependency:", e)
    print("Install with: python -m pip install torch torchvision timm opencv-python pillow open3d")
    sys.exit(1)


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


def extract_bone_mask_classical(image, blur=7, min_area=500):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, th = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blur, blur))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(opened)
    if contours:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
                break
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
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


def depth_to_mesh(image, depth, out_path, scale=1.0, mask=None, debug_dir=None, bilateral_d=9, poisson_depth=8, smooth_iters=2):
    h, w = depth.shape
    depth_uint8 = (depth * 255).astype(np.uint8)
    depth_d = cv2.bilateralFilter(depth_uint8, d=bilateral_d, sigmaColor=75, sigmaSpace=75)
    depth = depth_d.astype(np.float32) / 255.0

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
    fx = fy = max(w, h)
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

    voxel_size = max(1.0, min(w, h) / 256.0)
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=5.0, max_nn=30))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=poisson_depth)
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox)

    try:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=20000)
    except Exception:
        pass
    try:
        mesh = mesh.filter_smooth_simple(number_of_iterations=smooth_iters)
    except Exception:
        pass
    mesh.compute_vertex_normals()

    base_color = np.array([0.94, 0.92, 0.85])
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
        thr = np.percentile(grads_at_verts, 95) if grads_at_verts.size > 0 else 1e9
        seam_mask = grads_at_verts > max(0.02, thr * 0.2)
        colors_v[seam_mask] = np.array([0.85, 0.55, 0.16])
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors_v)

    if debug_dir:
        try:
            o3d.io.write_point_cloud(os.path.join(debug_dir, "debug.ply"), pcd)
            o3d.io.write_triangle_mesh(os.path.join(debug_dir, "debug_mesh.ply"), mesh)
        except Exception:
            pass

    o3d.io.write_triangle_mesh(out_path, mesh, write_triangle_uvs=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', '-i', required=True)
    p.add_argument('--output', '-o', required=True)
    p.add_argument('--use-seg', action='store_true', help='Use UNet segmentation if weights available')
    p.add_argument('--seg-weights', default=os.path.join(os.path.dirname(__file__), 'segmentation', 'bone_unet.pth'))
    p.add_argument('--blur', type=int, default=7)
    p.add_argument('--min-area', type=int, default=500)
    p.add_argument('--bilateral-d', type=int, default=9)
    p.add_argument('--poisson-depth', type=int, default=8)
    p.add_argument('--smooth-iters', type=int, default=2)
    p.add_argument('--debug-dir', default=None)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    inp = args.input
    outp = args.output

    if not os.path.exists(inp):
        print("Input not found:", inp)
        sys.exit(1)

    img = cv2.imread(inp)
    if img is None:
        print("Failed to load image:", inp)
        sys.exit(1)

    depth = midas_depth(img)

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
                mask = extract_bone_mask_classical(img, blur=args.blur, min_area=args.min_area)
        else:
            print("[generate_3d] Segmentation weights not found, using classical mask")
            mask = extract_bone_mask_classical(img, blur=args.blur, min_area=args.min_area)
    else:
        mask = extract_bone_mask_classical(img, blur=args.blur, min_area=args.min_area)

    print(f"[generate_3d] Mask sum: {np.sum(mask) if mask is not None else 0}")

    if mask is not None and mask.sum() > 0:
        img_c, depth_c, mask_c, bbox = crop_to_mask(img, depth, mask)
        debug_dir = args.debug_dir or os.path.join(os.path.dirname(outp), 'debug')
        try:
            depth_to_mesh(img_c, depth_c, outp, scale=1.0, mask=mask_c, debug_dir=debug_dir, bilateral_d=args.bilateral_d, poisson_depth=args.poisson_depth, smooth_iters=args.smooth_iters)
        except Exception as e:
            print("[generate_3d] Mesh generation on cropped image failed, trying full image:", e)
            depth_to_mesh(img, depth, outp, scale=1.0, mask=mask, debug_dir=debug_dir, bilateral_d=args.bilateral_d, poisson_depth=args.poisson_depth, smooth_iters=args.smooth_iters)
    else:
        depth_to_mesh(img, depth, outp, scale=1.0, mask=None, debug_dir=args.debug_dir or os.path.join(os.path.dirname(outp), 'debug'), bilateral_d=args.bilateral_d, poisson_depth=args.poisson_depth, smooth_iters=args.smooth_iters)

    print("Saved", outp)
