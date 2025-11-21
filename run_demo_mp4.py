#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright (c) 2023, NVIDIA CORPORATION.
# Converted to RGB-MP4 + multi-object wrapper by ChatGPT (2025-10-29).

import os, argparse, logging, cv2, imageio, numpy as np, trimesh
import nvdiffrast.torch as dr  # assuming FoundationPose uses nvdiffrast
from pathlib import Path

# ---- import your project utilities (as in the original script) ----
from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
from datareader import depth2xyzmap, toOpen3dCloud, draw_posed_3d_box, draw_xyz_axis
import open3d as o3d  # used only if you enable debug>=3

# ---------------- utilities ----------------

def set_logging_format():
    logging.basicConfig(
        format='[%(levelname)s %(asctime)s] %(message)s',
        datefmt='%H:%M:%S',
        level=logging.INFO)

def set_seed(seed=0):
    import random, torch
    np.random.seed(seed)
    random.seed(seed)
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

def load_video_frames(mp4_path):
    """Return list of RGB frames and (H, W)."""
    vr = imageio.get_reader(mp4_path)
    frames = []
    for f in vr:
        if f.ndim == 3 and f.shape[2] == 3:
            frames.append(f[..., ::-1])  # BGR->RGB if needed later for cv2 overlay
        else:
            frames.append(f)
    vr.close()
    if not frames:
        raise RuntimeError("No frames decoded from video.")
    H, W = frames[0].shape[:2]
    return frames, (H, W)

def default_intrinsics(W, H, fscale=1.2):
    """
    Simple pinhole intrinsics guess (pixels). 
    fx=fy=fscale*max(H,W), principal point at image center.
    """
    f = fscale * max(W, H)
    cx, cy = W / 2.0, H / 2.0
    K = np.array([[f, 0, cx],
                  [0, f, cy],
                  [0, 0,  1]], dtype=np.float32)
    return K

def oriented_bbox_from_mesh(mesh: trimesh.Trimesh):
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2, 3)
    return to_origin, bbox

# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser(description="MP4 multi-object FoundationPose tracker (RGB-only wrapper).")
    parser.add_argument("--video", type=str, required=True, help="Path to input .mp4")
    parser.add_argument("--mesh_files", type=str, nargs="+", required=True, help="List of mesh .obj files (one per object)")
    parser.add_argument("--out", type=str, default="tracked_overlay.mp4", help="Output overlaid video")
    parser.add_argument("--est_refine_iter", type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=2)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default="debug")
    parser.add_argument("--fps", type=float, default=None, help="Write FPS (fallback: inferred from input if available)")
    args = parser.parse_args()

    set_logging_format()
    set_seed(0)

    os.makedirs(args.debug_dir, exist_ok=True)
    os.makedirs(f"{args.debug_dir}/track_vis", exist_ok=True)
    os.makedirs(f"{args.debug_dir}/ob_in_cam", exist_ok=True)

    # --- video IO ---
    frames, (H, W) = load_video_frames(args.video)
    logging.info(f"Loaded {len(frames)} frames at {W}x{H}")

    # Try to infer FPS from source using cv2 (optional)
    fps_out = args.fps
    try:
        cap = cv2.VideoCapture(args.video)
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not fps_out or fps_out <= 0:
            fps_out = src_fps if src_fps and src_fps > 0 else 24.0
    except Exception:
        fps_out = fps_out or 24.0

    # --- camera intrinsics (coarse guess) ---
    K = default_intrinsics(W, H, fscale=1.2)

    # --- GL context for rasterization ---
    glctx = dr.RasterizeCudaContext()

    # --- build one tracker per mesh ---
    objects = []
    for mesh_path in args.mesh_files:
        mesh = trimesh.load(mesh_path)
        scorer  = ScorePredictor()
        refiner = PoseRefinePredictor()
        est = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            debug_dir=args.debug_dir,
            debug=args.debug,
            glctx=glctx
        )
        to_origin, bbox = oriented_bbox_from_mesh(mesh)
        objects.append({
            "name": Path(mesh_path).stem,
            "mesh": mesh,
            "est": est,
            "to_origin": to_origin,
            "bbox": bbox,
            "pose": None,      # will be filled after first-frame register
        })
    logging.info(f"Initialized {len(objects)} object trackers.")

    # --- dummy depth & mask (replace with real sources for accuracy) ---
    dummy_depth = np.ones((H, W), dtype=np.float32)  # 1 meter everywhere
    full_mask   = np.ones((H, W), dtype=bool)

    # --- writer ---
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(args.out, fourcc, fps_out, (W, H))

    # --- main loop ---
    for i, rgb in enumerate(frames):
        # color is RGB; cv2 drawing expects BGR later
        color = rgb.copy()

        if i == 0:
            # Initial register for each object independently
            for obj in objects:
                logging.info(f"[frame {i}] Registering '{obj['name']}'")
                try:
                    pose = obj["est"].register(
                        K=K, rgb=color, depth=dummy_depth, ob_mask=full_mask,
                        iteration=args.est_refine_iter
                    )
                    obj["pose"] = pose
                    # Save 4x4 for frame i
                    np.savetxt(f"{args.debug_dir}/ob_in_cam/{obj['name']}_{i:06d}.txt", pose.reshape(4, 4))
                except Exception as e:
                    logging.warning(f"Registration failed for {obj['name']}: {e}")
                    obj["pose"] = None
        else:
            # Track each object
            for obj in objects:
                if obj["pose"] is None:
                    continue
                try:
                    pose = obj["est"].track_one(
                        rgb=color, depth=dummy_depth, K=K,
                        iteration=args.track_refine_iter
                    )
                    obj["pose"] = pose
                    np.savetxt(f"{args.debug_dir}/ob_in_cam/{obj['name']}_{i:06d}.txt", pose.reshape(4, 4))
                except Exception as e:
                    logging.warning(f"Tracking failed for {obj['name']} at frame {i}: {e}")
                    obj["pose"] = None

        # --- overlay rendering (axes + 3D bbox per object with a distinct tint) ---
        vis_bgr = color[..., ::-1].copy()  # cv2 expects BGR for drawing
        for obj in objects:
            if obj["pose"] is None:
                continue
            center_pose = obj["pose"] @ np.linalg.inv(obj["to_origin"])

            # 3D bbox overlay
            vis_bgr = draw_posed_3d_box(
                K=K, img=vis_bgr[..., ::-1], ob_in_cam=center_pose,
                bbox=obj["bbox"]
            )[..., ::-1]  # keep BGR for cv2

            # XYZ axis
            vis_bgr = draw_xyz_axis(
                vis_bgr[..., ::-1], ob_in_cam=center_pose,
                scale=0.1, K=K, thickness=3, transparency=0, is_input_rgb=True
            )[..., ::-1]

            # Put a small label
            cv2.putText(vis_bgr, obj["name"], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis_bgr, obj["name"], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

        # write frame
        vw.write(vis_bgr)

        # optional debug images
        if args.debug >= 2:
            imageio.imwrite(f"{args.debug_dir}/track_vis/{i:06d}.png", vis_bgr[..., ::-1])

        if args.debug >= 1:
            cv2.imshow("tracked", vis_bgr)
            cv2.waitKey(1)

    vw.release()
    cv2.destroyAllWindows()
    logging.info(f"Done. Wrote overlaid video to: {args.out}")

if __name__ == "__main__":
    main()
