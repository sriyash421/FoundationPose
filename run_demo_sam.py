# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Demo script that uses Meta's Segment Anything (SAM) to obtain
the first-frame object mask and then runs the standard
FoundationPose demo/tracking.

This uses the official `segment-anything` repository from Meta.
Install it (and its dependencies) with e.g.:

  pip install git+https://github.com/facebookresearch/segment-anything.git

You also need a SAM checkpoint, e.g. `sam_vit_h_4b8939.pth` from:
https://github.com/facebookresearch/segment-anything#model-checkpoints
"""

import argparse
import os

import cv2
import numpy as np
import torch

from estimater import *  # noqa: F401,F403
from datareader import *  # noqa: F401,F403

from segment_anything import sam_model_registry, SamPredictor

try:
  from groundingdino.util.inference import Model as GroundingDINOModel
except ImportError:  # pragma: no cover - optional dependency
  GroundingDINOModel = None


_sam_predictor_cache = {}
_grounding_dino_model = None


def _get_sam_predictor(sam_checkpoint, model_type="vit_h"):
  """Load (and cache) a SAM model wrapped in `SamPredictor`."""
  global _sam_predictor_cache
  key = (sam_checkpoint, model_type)
  if key in _sam_predictor_cache:
    return _sam_predictor_cache[key]

  if sam_checkpoint is None or not os.path.isfile(sam_checkpoint):
    raise FileNotFoundError(
      f"SAM checkpoint not found: {sam_checkpoint}. "
      "Download a checkpoint from the official Segment Anything repo "
      "and pass its path via --sam_checkpoint."
    )

  sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  sam.to(device)
  predictor = SamPredictor(sam)
  _sam_predictor_cache[key] = predictor
  return predictor


def _get_grounding_dino(cfg_path, weights_path, device=None):
  """Load (and cache) a GroundingDINO model."""
  global _grounding_dino_model
  if _grounding_dino_model is not None:
    return _grounding_dino_model

  if GroundingDINOModel is None:
    raise ImportError(
      "groundingdino is not installed. Install it before using headless mode "
      "or disable --headless."
    )

  if cfg_path is None or weights_path is None:
    raise ValueError("GroundingDINO config and weights paths must be provided in headless mode.")

  if not os.path.isfile(cfg_path):
    raise FileNotFoundError(f"GroundingDINO config not found: {cfg_path}")
  if not os.path.isfile(weights_path):
    raise FileNotFoundError(f"GroundingDINO weights not found: {weights_path}")

  if device is None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

  model = GroundingDINOModel(
    model_config_path=cfg_path,
    model_checkpoint_path=weights_path,
    device=device,
  )
  _grounding_dino_model = model
  return model


def _run_grounding_dino_boxes(image_bgr, text_prompt, cfg_path, weights_path, box_threshold, text_threshold):
  """Return boxes (N, 4) from GroundingDINO for the given text prompt."""
  model = _get_grounding_dino(cfg_path, weights_path)
  image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
  boxes, _, _ = model.predict_with_caption(
    image=image_rgb,
    caption=text_prompt,
    box_threshold=box_threshold,
    text_threshold=text_threshold,
  )
  if boxes is None or len(boxes) == 0:
    raise RuntimeError(f"GroundingDINO found no boxes for prompt '{text_prompt}'.")
  return np.asarray(boxes, dtype=np.float32)


def get_sam_mask_for_object(
  image_bgr,
  object_name,
  sam_checkpoint=None,
  model_type="vit_h",
  headless=False,
  groundingdino_cfg=None,
  groundingdino_weights=None,
  groundingdino_box_thresh=0.3,
  groundingdino_text_thresh=0.25,
):
  """Return a boolean mask for `object_name` in the given BGR image.

  - In non-headless mode, we use a click-based prompt via SamPredictor.
  - In headless mode, we require GroundingDINO boxes to condition SAM.
  """
  image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

  if not headless:
    # Click-based interaction: user clicks the object in the first frame.
    predictor = _get_sam_predictor(sam_checkpoint, model_type)
    predictor.set_image(image_rgb)

    click = {"pt": None}

    def _mouse_cb(event, x, y, flags, param):  # noqa: ARG001
      if event == cv2.EVENT_LBUTTONDOWN:
        click["pt"] = (x, y)

    tmp_win = "Click Object for SAM"
    cv2.namedWindow(tmp_win, cv2.WINDOW_NORMAL)
    cv2.imshow(tmp_win, image_bgr)
    cv2.setMouseCallback(tmp_win, _mouse_cb)

    # Wait until a click is recorded
    while click["pt"] is None:
      if cv2.waitKey(10) & 0xFF == 27:  # ESC to cancel
        break
    cv2.destroyWindow(tmp_win)

    if click["pt"] is None:
      raise RuntimeError("No click recorded for SAM prompt.")

    cx, cy = click["pt"]
    input_point = np.array([[cx, cy]])
    input_label = np.array([1], dtype=np.int32)

    masks, scores, _ = predictor.predict(
      point_coords=input_point,
      point_labels=input_label,
      multimask_output=True,
    )

    if masks is None or len(masks) == 0:
      raise RuntimeError("SAM predictor did not return any masks.")

    best_idx = int(np.argmax(scores))
    mask = masks[best_idx]
    return np.asarray(mask).astype(bool)

  if groundingdino_cfg is None or groundingdino_weights is None:
    raise ValueError(
      "GroundingDINO cfg/weights must be provided when --headless is set. "
      "Disable headless mode or supply the arguments."
    )

  boxes_xyxy = _run_grounding_dino_boxes(
    image_bgr=image_bgr,
    text_prompt=object_name,
    cfg_path=groundingdino_cfg,
    weights_path=groundingdino_weights,
    box_threshold=groundingdino_box_thresh,
    text_threshold=groundingdino_text_thresh,
  )

  predictor = _get_sam_predictor(sam_checkpoint, model_type)
  predictor.set_image(image_rgb)

  best_mask = None
  best_score = -1.0
  for box in boxes_xyxy:
    masks, scores, _ = predictor.predict(
      box=box,
      multimask_output=True,
    )
    if masks is None or len(masks) == 0:
      continue
    idx = int(np.argmax(scores))
    if scores[idx] > best_score:
      best_score = float(scores[idx])
      best_mask = masks[idx]

  if best_mask is None:
    raise RuntimeError(
      "SAM could not generate a mask from the GroundingDINO boxes. "
      "Verify the prompt or thresholds."
    )

  return np.asarray(best_mask).astype(bool)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  code_dir = os.path.dirname(os.path.realpath(__file__))
  parser.add_argument('--mesh_file', type=str, default=f'{code_dir}/demo_data/mustard0/mesh/textured_simple.obj')
  parser.add_argument('--test_scene_dir', type=str, default=f'{code_dir}/demo_data/mustard0')
  parser.add_argument('--video', type=str, default=None, help='Path to input .mp4 video (uses all frames)')
  parser.add_argument('--object_name', type=str, default='mustard bottle', help='Semantic name of object for SAM')
  parser.add_argument('--sam_checkpoint', type=str, default=None, help='Path to SAM checkpoint if needed')
  parser.add_argument('--sam_model_type', type=str, default='vit_h', help='SAM model type identifier')
  parser.add_argument('--groundingdino_cfg', type=str, default=None, help='Path to GroundingDINO config (.py)')
  parser.add_argument('--groundingdino_weights', type=str, default=None, help='Path to GroundingDINO checkpoint (.pth)')
  parser.add_argument('--groundingdino_box_thresh', type=float, default=0.3, help='GroundingDINO box threshold')
  parser.add_argument('--groundingdino_text_thresh', type=float, default=0.25, help='GroundingDINO text threshold')
  parser.add_argument('--est_refine_iter', type=int, default=5)
  parser.add_argument('--track_refine_iter', type=int, default=2)
  parser.add_argument('--debug', type=int, default=1)
  parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug_sam')
  parser.add_argument('--headless', action='store_true', help='Do not open a window; dump visualization to video file')
  args = parser.parse_args()

  set_logging_format()
  set_seed(0)

  mesh = trimesh.load(args.mesh_file)

  # Helper: simple pinhole intrinsics guess when using a video input
  def default_intrinsics(W, H, fscale=1.2):
    f = fscale * max(W, H)
    cx, cy = W / 2.0, H / 2.0
    K = np.array([[f, 0, cx],
                  [0, f, cy],
                  [0, 0,  1]], dtype=np.float32)
    return K

  debug = args.debug
  debug_dir = args.debug_dir
  os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

  to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
  bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2, 3)

  scorer = ScorePredictor()
  refiner = PoseRefinePredictor()
  glctx = dr.RasterizeCudaContext()
  est = FoundationPose(
    model_pts=mesh.vertices,
    model_normals=mesh.vertex_normals,
    mesh=mesh,
    scorer=scorer,
    refiner=refiner,
    debug_dir=debug_dir,
    debug=debug,
    glctx=glctx,
  )
  logging.info("estimator initialization done")

  # Support reading from an mp4 video (if provided) or fallback to the
  # original YcbineoatReader which expects a folder of images.
  if args.video is not None:
    # Read frames using OpenCV (BGR order), keep them in memory for simple access.
    cap = cv2.VideoCapture(args.video)
    frames = []
    while True:
      ret, fr = cap.read()
      if not ret:
        break
      frames.append(fr)
    cap.release()
    if len(frames) == 0:
      raise RuntimeError(f'No frames found in video: {args.video}')

    H, W = frames[0].shape[:2]
    K_video = default_intrinsics(W, H, fscale=1.2)

    class VideoReader:
      def __init__(self, frames, K):
        self.frames = frames
        self.K = K
        self.color_files = list(range(len(frames)))
        self.id_strs = [f'frame_{i:06d}' for i in range(len(frames))]
      def get_color(self, i):
        return self.frames[i]
      def get_depth(self, i):
        # No depth in an RGB video — use a coarse dummy depth of 1m
        h, w = self.frames[0].shape[:2]
        return np.ones((h, w), dtype=np.float32)
      def get_mask(self, i):
        h, w = self.frames[0].shape[:2]
        return np.ones((h, w), dtype=bool)

    reader = VideoReader(frames, K_video)
  else:
    reader = YcbineoatReader(video_dir=args.test_scene_dir, shorter_side=None, zfar=np.inf)

  sam_mask = None

  # Optional video writer for headless mode
  video_writer = None
  mask_video_writer = None

  for i in range(len(reader.color_files)):
    logging.info(f'i:{i}')
    color = reader.get_color(i)
    depth = reader.get_depth(i)

    if i == 0:
      # Use SAM instead of `reader.get_mask(0)`.
      # `reader.get_color` returns RGB or BGR depending on implementation; in
      # the original demo, images are fed directly to OpenCV and vis utils.
      # Here we assume BGR; if your `YcbineoatReader` returns RGB, swap channels.
      image_for_sam = color  # adjust channel order if needed
      sam_mask = get_sam_mask_for_object(
        image_bgr=image_for_sam,
        object_name=args.object_name,
        sam_checkpoint=args.sam_checkpoint,
        model_type=args.sam_model_type,
        headless=args.headless,
        groundingdino_cfg=args.groundingdino_cfg,
        groundingdino_weights=args.groundingdino_weights,
        groundingdino_box_thresh=args.groundingdino_box_thresh,
        groundingdino_text_thresh=args.groundingdino_text_thresh,
      )
      if sam_mask.dtype != bool:
        sam_mask = sam_mask.astype(bool)

      pose = est.register(
        K=reader.K,
        rgb=color,
        depth=depth,
        ob_mask=sam_mask,
        iteration=args.est_refine_iter,
      )

      if debug >= 3:
        m = mesh.copy()
        m.apply_transform(pose)
        m.export(f'{debug_dir}/model_tf.obj')
        xyz_map = depth2xyzmap(depth, reader.K)
        valid = depth >= 0.001
        pcd = toOpen3dCloud(xyz_map[valid], color[valid])
        o3d.io.write_point_cloud(f'{debug_dir}/scene_complete.ply', pcd)
    else:
      pose = est.track_one(
        rgb=color,
        depth=depth,
        K=reader.K,
        iteration=args.track_refine_iter,
      )

    os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
    np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4, 4))

    if debug >= 1:
      center_pose = pose @ np.linalg.inv(to_origin)
      vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=center_pose, bbox=bbox)
      vis = draw_xyz_axis(
        color,
        ob_in_cam=center_pose,
        scale=0.1,
        K=reader.K,
        thickness=3,
        transparency=0,
        is_input_rgb=True,
      )

      if args.headless:
        # Initialize video writers lazily when first visualization is available
        if video_writer is None:
          os.makedirs(debug_dir, exist_ok=True)
          h_vis, w_vis = vis.shape[:2]
          fourcc = cv2.VideoWriter_fourcc(*'mp4v')
          out_path = os.path.join(debug_dir, 'track_vis.mp4')
          video_writer = cv2.VideoWriter(out_path, fourcc, 30.0, (w_vis, h_vis))

        # Also create a side-by-side RGB + SAM masks video
        if mask_video_writer is None:
          h, w = color.shape[:2]
          # For initialization, assume all panels are same size as input
          h_sbs, w_sbs = h, w * 3
          fourcc = cv2.VideoWriter_fourcc(*'mp4v')
          out_path_mask = os.path.join(debug_dir, 'rgb_mask_side_by_side.mp4')
          mask_video_writer = cv2.VideoWriter(out_path_mask, fourcc, 30.0, (w_sbs, h_sbs))

        # Write tracking visualization video (RGB to BGR)
        video_writer.write(vis[..., ::-1])

        # Prepare and write side-by-side frame with three panels:
        # [original RGB] [SAM all-masks viz] [largest SAM mask used]

        # Panel 1: original RGB
        panel_rgb = color.copy()

        # Panel 2: visualization of all SAM masks (if available)
        panel_all = color.copy()
        if sam_mask is not None:
          # sam_mask is the largest mask; for a simple "all masks" view,
          # we just overlay it with a different color map. If you later
          # expose raw SAM outputs, you can replace this with a true
          # multi-mask visualization.
          overlay_all = panel_all.copy()
          mask_bool_all = sam_mask.astype(bool)
          overlay_all[mask_bool_all] = [0, 255, 0]  # green overlay
          alpha_all = 0.5
          panel_all = cv2.addWeighted(overlay_all, alpha_all, panel_all, 1 - alpha_all, 0)

        # Panel 3: visualization of largest SAM mask (red overlay)
        panel_largest = color.copy()
        if sam_mask is not None:
          mask_bool = sam_mask.astype(bool)
          overlay = panel_largest.copy()
          overlay[mask_bool] = [0, 0, 255]  # red overlay
          alpha = 0.5
          panel_largest = cv2.addWeighted(overlay, alpha, panel_largest, 1 - alpha, 0)

        side_by_side = np.concatenate([panel_rgb, panel_all, panel_largest], axis=1)
        mask_video_writer.write(side_by_side[..., ::-1])
      else:
        cv2.imshow('1', vis[..., ::-1])
        cv2.waitKey(1)

    if debug >= 2:
      os.makedirs(f'{debug_dir}/track_vis', exist_ok=True)
      imageio.imwrite(f'{debug_dir}/track_vis/{reader.id_strs[i]}.png', vis)

  if video_writer is not None:
    video_writer.release()
  if mask_video_writer is not None:
    mask_video_writer.release()
