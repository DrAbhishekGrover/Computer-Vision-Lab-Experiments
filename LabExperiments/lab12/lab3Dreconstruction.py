import cv2
import numpy as np
import matplotlib.pyplot as plt
#import open3d as o3d
import pyvista as pv

def load_middlebury_calib(calib_path: str) -> dict:
    
    calib = {}
    with open(calib_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()

            if val.startswith("[") and val.endswith("]"):
                # Parse matrix strings like "[fx 0 cx; 0 fy cy; 0 0 1]"
                rows = val[1:-1].split(";")
                mat = np.array(
                    [[float(x) for x in row.strip().split()] for row in rows],
                    dtype=np.float64,
                )
                calib[key] = mat
            else:
                try:
                    calib[key] = float(val)
                except ValueError:
                    calib[key] = val
    return calib
calib=load_middlebury_calib("3Ddata/calib.txt")

def compute_disparity_sgbm(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:

    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

    min_disp = 0
    num_disp = 128
    block_size = 7

    matcher = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size**2,
        P2=32 * 3 * block_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    disp_16s = matcher.compute(left_gray, right_gray).astype(np.float32)
    return disp_16s / 16.0
imgl=cv2.imread("3Ddata/imleft.png")
imgr=cv2.imread("3Ddata/imright.png")
disparity=compute_disparity_sgbm(imgl,imgr)
h, w = disparity.shape
eff_disp = disparity + calib["doffs"]
valid = (disparity > 0.0) & (eff_disp > 1e-3) & np.isfinite(disparity)

depth = np.zeros_like(disparity, dtype=np.float64)
depth[valid] = (calib["cam0"][0,0] * calib["baseline"]) / eff_disp[valid]

# Clip display ranges at percentiles so extreme values don't wash out contrast
disp_vis = np.where(disparity > 0.0, disparity, np.nan)
d_vmin, d_vmax = np.nanpercentile(disp_vis, [2, 98]) if np.any(disparity > 0.0) else (0.0, 1.0)

depth_vis = np.where(valid, depth, np.nan)
z_vmin, z_vmax = np.nanpercentile(depth_vis, [2, 98]) if np.any(valid) else (0.0, 1.0)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

axes[0, 0].imshow(imgl)
axes[0, 0].set_title("Left Image (im0)")
axes[0, 0].axis("off")

im1 = axes[0, 1].imshow(disp_vis, cmap="jet", vmin=d_vmin, vmax=d_vmax)
axes[0, 1].set_title("Disparity d = x_L - x_R (px)")
axes[0, 1].axis("off")
fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

im2 = axes[1, 0].imshow(depth_vis, cmap="plasma", vmin=z_vmin, vmax=z_vmax)
axes[1, 0].set_title("Depth Z = fB / (d + doffs)")
axes[1, 0].axis("off")
fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

axes[1, 1].imshow(valid, cmap="gray")
axes[1, 1].set_title("Valid Back-Projected Pixels")
axes[1, 1].axis("off")

plt.tight_layout()
plt.show()


def depth_to_grid_mesh(
    depth: np.ndarray,
    valid: np.ndarray,
    cam0: np.ndarray,
    left_bgr: np.ndarray | None = None,
    stride: int = 2,
    max_depth_diff_ratio: float = 0.08,
) -> pv.PolyData:
    
    # Clip extreme depth outliers (e.g., 1st to 99th percentile of valid depths)
    z_clean = depth.copy().astype(np.float64)
    valid_clean = valid & np.isfinite(z_clean) & (z_clean > 0)
    if not np.any(valid_clean):
        raise ValueError("No valid depth pixels found.")

    z_low, z_high = np.percentile(z_clean[valid_clean], [1, 99])
    z_clean = np.clip(z_clean, z_low, z_high)

    # Subsample grid cleanly
    z_sub = z_clean[::stride, ::stride]
    v_sub = valid_clean[::stride, ::stride]
    h_s, w_s = z_sub.shape

    fx, fy = float(cam0[0, 0]), float(cam0[1, 1])
    cx, cy = float(cam0[0, 2]), float(cam0[1, 2])

    u_idx, v_idx = np.meshgrid(
        np.arange(w_s, dtype=np.float64) * stride,
        np.arange(h_s, dtype=np.float64) * stride,
    )

    x = (u_idx - cx) * z_sub / fx
    y = (v_idx - cy) * z_sub / fy
    points = np.column_stack((x.ravel(), y.ravel(), z_sub.ravel()))

    # Grid vertex indices: shape (h_s, w_s)
    nid = np.arange(h_s * w_s, dtype=np.int64).reshape(h_s, w_s)

    # Two triangles per quad cell:
    # Quad corners: tl (top-left), tr (top-right), bl (bottom-left), br (bottom-right)
    tl = nid[:-1, :-1]
    tr = nid[:-1, 1:]
    bl = nid[1:, :-1]
    br = nid[1:, 1:]

    v_tl = v_sub[:-1, :-1]
    v_tr = v_sub[:-1, 1:]
    v_bl = v_sub[1:, :-1]
    v_br = v_sub[1:, 1:]

    z_tl = z_sub[:-1, :-1]
    z_tr = z_sub[:-1, 1:]
    z_bl = z_sub[1:, :-1]
    z_br = z_sub[1:, 1:]

    # Triangle 1: (tl, bl, tr)
    mask1 = v_tl & v_bl & v_tr
    max_z1 = np.maximum.reduce([z_tl, z_bl, z_tr])
    min_z1 = np.minimum.reduce([z_tl, z_bl, z_tr])
    mask1 &= (max_z1 - min_z1) <= max_depth_diff_ratio * np.maximum(max_z1, 1e-6)
    t1 = np.column_stack((tl[mask1], bl[mask1], tr[mask1]))

    # Triangle 2: (tr, bl, br)
    mask2 = v_tr & v_bl & v_br
    max_z2 = np.maximum.reduce([z_tr, z_bl, z_br])
    min_z2 = np.minimum.reduce([z_tr, z_bl, z_br])
    mask2 &= (max_z2 - min_z2) <= max_depth_diff_ratio * np.maximum(max_z2, 1e-6)
    t2 = np.column_stack((tr[mask2], bl[mask2], br[mask2]))

    triangles = np.vstack((t1, t2))
    # PyVista faces format: [3, v0, v1, v2, 3, v3, v4, v5, ...]
    faces = np.hstack((np.full((len(triangles), 1), 3, dtype=np.int64), triangles)).ravel()

    mesh = pv.PolyData(points, faces)

    if left_bgr is not None:
        left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        rgb_sub = left_rgb[::stride, ::stride].reshape(-1, 3)
        mesh.point_data["RGB"] = rgb_sub

    plotter = pv.Plotter()
    if "RGB" in mesh.point_data:
        plotter.add_mesh(mesh, scalars="RGB", rgb=True)
    else:
        plotter.add_mesh(mesh, color="lightblue")
    plotter.add_axes()
    plotter.show()

    return mesh

mesh = depth_to_grid_mesh(
    depth=depth,
    valid=valid,
    cam0=calib["cam0"],
    left_bgr=imgl,
    stride=2,                  # Try stride=1 for full detail if it's fast enough
    max_depth_diff_ratio=0.08, # Lower (e.g. 0.04) if edges still stretch; higher (e.g. 0.15) if holes appear
)
