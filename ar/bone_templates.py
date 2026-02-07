#!/usr/bin/env python
"""
Pre-designed 3D full leg bone templates with clean bone material and fracture highlighting.
"""
import numpy as np
import open3d as o3d


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def create_full_leg_bones(image=None, fracture_region=None, scale=1.0):
    """
    Create anatomically-designed FULL LEG bone structure (femur, tibia, fibula, foot).
    Uses clean bone material and optional fracture highlighting.
    
    Args:
        image: Input image (used only for size mapping of fracture region)
        fracture_region: (x, y, w, h) bounding box in pixel coordinates
        scale: Scale factor for the model
        
    Returns:
        Combined triangle mesh with clean material and fracture highlighting
    """
    meshes = []

    # ==================== FEMUR (Upper Leg Bone) ====================
    femur_height = 1.05 * scale
    femur_mesh = create_tapered_cylinder(
        height=femur_height,
        radius_top=0.065 * scale,
        radius_bottom=0.045 * scale,
        segments=40,
        angle_div=24,
        scale_x=0.95,
        scale_z=1.10,
        x_offset=0.0,
        y_offset=0.9 * scale,
        z_offset=0.0
    )
    meshes.append(("femur", femur_mesh))

    # Upper femur features (neck + trochanter) for a more realistic silhouette
    femur_neck = create_ellipsoid(
        center=np.array([0.04 * scale, 1.40 * scale, 0.05 * scale]),
        radii=np.array([0.08, 0.05, 0.06]) * scale,
        resolution=18
    )
    trochanter = create_ellipsoid(
        center=np.array([-0.05 * scale, 1.35 * scale, 0.02 * scale]),
        radii=np.array([0.08, 0.09, 0.07]) * scale,
        resolution=18
    )
    meshes.append(("femur_neck", femur_neck))
    meshes.append(("trochanter", trochanter))
    
    # ==================== TIBIA (Shin Bone) ====================
    # Large weight-bearing bone on front/medial side of lower leg
    tibia_height = 0.9 * scale
    tibia_mesh = create_tapered_cylinder(
        height=tibia_height,
        radius_top=0.055 * scale,
        radius_bottom=0.035 * scale,
        segments=36,
        angle_div=20,
        scale_x=1.05,
        scale_z=0.85,
        x_offset=0.0,
        y_offset=-0.1 * scale,
        z_offset=0.0
    )
    meshes.append(("tibia", tibia_mesh))
    
    # ==================== FIBULA (Lateral Leg Bone) ====================
    # Smaller bone on outer side of leg
    fibula_mesh = create_tapered_cylinder(
        height=tibia_height * 0.95,
        radius_top=0.022 * scale,
        radius_bottom=0.013 * scale,
        segments=34,
        angle_div=16,
        scale_x=0.90,
        scale_z=1.00,
        x_offset=0.09 * scale,
        y_offset=-0.12 * scale,
        z_offset=0.0
    )
    meshes.append(("fibula", fibula_mesh))

    # ==================== KNEE FEATURES ====================
    knee_center = np.array([0.0, 0.38 * scale, 0.02 * scale])
    lateral_condyle = create_ellipsoid(
        center=knee_center + np.array([0.055 * scale, -0.03 * scale, 0.0]),
        radii=np.array([0.075, 0.055, 0.075]) * scale,
        resolution=18
    )
    medial_condyle = create_ellipsoid(
        center=knee_center + np.array([-0.055 * scale, -0.03 * scale, 0.0]),
        radii=np.array([0.075, 0.055, 0.075]) * scale,
        resolution=18
    )
    tibial_plateau = create_ellipsoid(
        center=np.array([0.0, 0.29 * scale, 0.02 * scale]),
        radii=np.array([0.10, 0.035, 0.085]) * scale,
        resolution=18
    )

    # Patella (kneecap) – placed anterior to the knee
    patella = create_ellipsoid(
        center=np.array([0.0, 0.33 * scale, 0.10 * scale]),
        radii=np.array([0.045, 0.035, 0.030]) * scale,
        resolution=16
    )
    meshes.append(("knee_condyle_lat", lateral_condyle))
    meshes.append(("knee_condyle_med", medial_condyle))
    meshes.append(("tibial_plateau", tibial_plateau))
    meshes.append(("patella", patella))
    
    # ==================== ANKLE/FOOT BONES ====================
    # Talus (ankle bone)
    talus = create_ellipsoid(
        center=np.array([0.0, -0.55 * scale, 0.01 * scale]),
        radii=np.array([0.08, 0.05, 0.07]) * scale,
        resolution=18
    )
    meshes.append(("talus", talus))
    
    # Calcaneus (heel bone)
    calcaneus = create_ellipsoid(
        center=np.array([0.0, -0.72 * scale, -0.16 * scale]),
        radii=np.array([0.07, 0.10, 0.09]) * scale,
        resolution=18
    )
    meshes.append(("calcaneus", calcaneus))

    # Ankle malleoli (tibia/fibula ends)
    medial_malleolus = create_ellipsoid(
        center=np.array([-0.05 * scale, -0.52 * scale, 0.02 * scale]),
        radii=np.array([0.04, 0.045, 0.035]) * scale,
        resolution=16
    )
    lateral_malleolus = create_ellipsoid(
        center=np.array([0.07 * scale, -0.55 * scale, 0.02 * scale]),
        radii=np.array([0.04, 0.045, 0.035]) * scale,
        resolution=16
    )
    meshes.append(("medial_malleolus", medial_malleolus))
    meshes.append(("lateral_malleolus", lateral_malleolus))
    
    # 5 Metatarsals (foot long bones)
    for i in range(5):
        x_offset = (i - 2) * 0.045 * scale
        y_offset = -0.82 * scale - (i * 0.01 * scale)
        z_offset = 0.06 * scale + (i * 0.004 * scale)
        length = 0.13 * scale - (i * 0.01 * scale)
        metatarsal = create_rounded_bone(
            center=np.array([x_offset, y_offset, z_offset]),
            size=np.array([0.025, length, 0.03]) * scale
        )
        meshes.append((f"metatarsal_{i}", metatarsal))
    
    # Phalanges (toes)
    for i in range(5):
        x_offset = (i - 2) * 0.045 * scale
        y_offset = -0.95 * scale - (i * 0.01 * scale)
        z_offset = 0.11 * scale + (i * 0.004 * scale)
        length = 0.08 * scale - (i * 0.005 * scale)
        phalanx = create_rounded_bone(
            center=np.array([x_offset, y_offset, z_offset]),
            size=np.array([0.02, length, 0.024]) * scale
        )
        meshes.append((f"phalanx_{i}", phalanx))

    # Femoral head (simple hip joint cap)
    hip_head = create_ellipsoid(
        center=np.array([0.07 * scale, 1.46 * scale, 0.02 * scale]),
        radii=np.array([0.075, 0.075, 0.075]) * scale,
        resolution=20
    )
    meshes.append(("hip_head", hip_head))

    # ==================== POSE (Slight Knee Bend) ====================
    knee_joint = np.array([0.0, 0.38 * scale, 0.0])
    bend_rad = np.deg2rad(-10.0)
    bend_rot = o3d.geometry.get_rotation_matrix_from_xyz((bend_rad, 0.0, 0.0))
    for name, mesh in meshes:
        if name in ("tibia", "fibula", "talus", "calcaneus") or name.startswith("metatarsal") or name.startswith("phalanx"):
            mesh.rotate(bend_rot, center=knee_joint)
    
    # Merge all bones
    combined_mesh = meshes[0][1]
    for name, mesh in meshes[1:]:
        combined_mesh += mesh
    
    # ==================== TEXTURE MAPPING ====================
    combined_mesh = apply_clean_material_with_fracture(
        combined_mesh,
        image_shape=None if image is None else image.shape[:2],
        fracture_region=fracture_region,
        scale=scale
    )

    # Side-view orientation (reference-style)
    side_rot = o3d.geometry.get_rotation_matrix_from_xyz((0.0, np.deg2rad(90.0), 0.0))
    combined_mesh.rotate(side_rot, center=combined_mesh.get_center())
    
    # Subtle smoothing for a more anatomical silhouette
    combined_mesh = combined_mesh.filter_smooth_simple(number_of_iterations=2)
    combined_mesh.compute_vertex_normals()
    
    return combined_mesh


def create_rounded_bone(center, size):
    """Create a smooth rounded bone segment"""
    # Backward-compatible: use an ellipsoid (looks far less blocky than a smoothed box)
    return create_ellipsoid(center=center, radii=size / 2.0, resolution=18)


def create_ellipsoid(center, radii, resolution=18):
    """Create an ellipsoid by scaling a sphere."""
    r = float(max(1e-6, np.max(radii)))
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=int(resolution))
    scale = np.array([radii[0] / r, radii[1] / r, radii[2] / r], dtype=np.float64)
    mesh.scale(1.0, center=(0.0, 0.0, 0.0))
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) * scale)
    mesh = mesh.filter_smooth_simple(number_of_iterations=1)
    mesh.translate(center)
    return mesh


def apply_clean_material_with_fracture(mesh, image_shape, fracture_region=None, scale=1.0):
    """
    Apply clean bone material and optional fracture highlighting using image-space mapping.

    Args:
        mesh: Triangle mesh
        image_shape: (height, width) for mapping fracture region
        fracture_region: (x, y, w, h) in pixel coordinates
        scale: Model scale
    """
    vertices = np.asarray(mesh.vertices)
    bone_color = np.array([0.96, 0.94, 0.86])
    vertex_colors = np.tile(bone_color, (len(vertices), 1))

    # Mild tonal variation along the limb axis (helps it look less "flat" without changing the material)
    min_y = float(vertices[:, 1].min())
    max_y = float(vertices[:, 1].max())
    span_y = max(max_y - min_y, 1e-6)
    y01 = (vertices[:, 1] - min_y) / span_y
    shade = 0.92 + 0.08 * (1.0 - np.abs(y01 - 0.5) * 2.0)  # slightly darker near ends
    vertex_colors *= shade.reshape(-1, 1)

    if fracture_region is None or image_shape is None:
        mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
        return mesh

    h_img, w_img = image_shape
    min_xyz = vertices.min(axis=0)
    max_xyz = vertices.max(axis=0)
    span = np.maximum(max_xyz - min_xyz, 1e-6)

    fx, fy, fw, fh = fracture_region
    center_x = fx + fw / 2
    center_y = fy + fh / 2
    max_dist = np.sqrt((fw / 2) ** 2 + (fh / 2) ** 2)

    for i, v in enumerate(vertices):
        u = (v[0] - min_xyz[0]) / span[0]
        v_img = 1.0 - (v[1] - min_xyz[1]) / span[1]
        img_x = u * w_img
        img_y = v_img * h_img

        if fx <= img_x < fx + fw and fy <= img_y < fy + fh:
            dist = np.sqrt((img_x - center_x) ** 2 + (img_y - center_y) ** 2)
            intensity = max(0.0, 1.0 - dist / max_dist)
            red = np.array([1.0, 0.15, 0.15])
            vertex_colors[i] = vertex_colors[i] * (1 - intensity) + red * intensity

    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    return mesh


def create_tapered_cylinder(height, radius_top, radius_bottom, segments, angle_div, scale_x, scale_z, x_offset, y_offset, z_offset):
    """Create a capped tapered cylindrical bone segment along Y axis."""
    vertices = []
    faces = []

    for i in range(segments + 1):
        t = i / segments
        radius = radius_top + t * (radius_bottom - radius_top)
        for j in range(angle_div):
            angle = 2 * np.pi * j / angle_div
            x = x_offset + (radius * np.cos(angle) * float(scale_x))
            z = z_offset + (radius * np.sin(angle) * float(scale_z))
            y = y_offset + t * height - height / 2
            vertices.append([x, y, z])

    for i in range(segments):
        for j in range(angle_div):
            j_next = (j + 1) % angle_div
            v0 = i * angle_div + j
            v1 = i * angle_div + j_next
            v2 = (i + 1) * angle_div + j
            v3 = (i + 1) * angle_div + j_next
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])

    # Caps (top and bottom)
    bottom_center_idx = len(vertices)
    vertices.append([x_offset, y_offset - height / 2, z_offset])
    top_center_idx = len(vertices)
    vertices.append([x_offset, y_offset + height / 2, z_offset])

    # bottom ring starts at 0, top ring starts at segments*angle_div
    bottom_ring = 0
    top_ring = segments * angle_div
    for j in range(angle_div):
        j_next = (j + 1) % angle_div
        faces.append([bottom_center_idx, bottom_ring + j_next, bottom_ring + j])
        faces.append([top_center_idx, top_ring + j, top_ring + j_next])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array(vertices))
    mesh.triangles = o3d.utility.Vector3iVector(np.array(faces))
    return mesh


def create_full_leg_with_overlay(image, fracture_region=None, scale=1.0):
    """
    Generate full leg bones with clean bone material and fracture highlighting.
    This is the main function to use.
    """
    print("[bone_templates] Creating full leg model with clean material...", flush=True)
    mesh = create_full_leg_bones(image=image, fracture_region=fracture_region, scale=scale)
    print(f"[bone_templates] Leg model created with {len(np.asarray(mesh.vertices))} vertices", flush=True)
    return mesh

