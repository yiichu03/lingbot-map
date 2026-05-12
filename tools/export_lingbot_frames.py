#!/usr/bin/env python3
"""Export LingBot-Map per-frame geometry predictions to NPZ files.

This script is intentionally additive: it reuses the repository's demo image
loading, model loading, inference, and postprocess functions, then writes a
small per-frame geometry packet for downstream probes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo import load_images, load_model, postprocess  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export LingBot-Map per-frame RGB/depth/camera outputs as NPZ files."
    )
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--image_folder", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--max_frames", type=int, default=100)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--save_world_points",
        action="store_true",
        help="Save world_points/world_points_conf if the existing model output provides them.",
    )
    return parser.parse_args()


def build_demo_args(args: argparse.Namespace) -> argparse.Namespace:
    """Create the minimal namespace expected by demo.load_model/load_images."""
    return argparse.Namespace(
        image_folder=args.image_folder,
        video_path=None,
        fps=10,
        first_k=args.max_frames * args.stride if args.max_frames and args.max_frames > 0 else None,
        stride=args.stride,
        rotate_clockwise_90=False,
        model_path=args.model_path,
        image_size=518,
        patch_size=14,
        mode="streaming",
        enable_3d_rope=True,
        max_frame_num=1024,
        num_scale_frames=8,
        keyframe_interval=1,
        kv_cache_sliding_window=64,
        camera_num_iterations=4,
        use_sdpa=True,
        compile=False,
        offload_to_cpu=True,
        window_size=64,
        overlap_size=16,
        overlap_keyframes=None,
    )


def select_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
    return torch.device(device_arg)


def tensor_to_numpy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return value


def prediction_to_numpy(predictions: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: tensor_to_numpy(value) for key, value in predictions.items()}


def rgb_from_images(images_cpu: torch.Tensor) -> np.ndarray:
    """Convert preprocessed LingBot images [S,3,H,W] or [1,S,3,H,W] to uint8 RGB."""
    if images_cpu.ndim == 5 and images_cpu.shape[0] == 1:
        images_cpu = images_cpu[0]
    if images_cpu.ndim != 4:
        raise ValueError(f"Expected images with shape [S,3,H,W], got {tuple(images_cpu.shape)}")
    rgb = images_cpu.detach().cpu().permute(0, 2, 3, 1).numpy()
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return rgb


def ensure_sequence_array(value: np.ndarray, num_frames: int, key: str) -> np.ndarray:
    if value.shape[0] == num_frames:
        return value
    if value.ndim >= 2 and value.shape[0] == 1 and value.shape[1] == num_frames:
        return value[0]
    raise ValueError(f"Prediction key {key!r} does not have a frame dimension matching {num_frames}: {value.shape}")


def to_homogeneous_4x4(extrinsic: np.ndarray) -> np.ndarray:
    ext = np.asarray(extrinsic)
    if ext.shape == (4, 4):
        return ext.astype(np.float32, copy=False)
    if ext.shape == (3, 4):
        out = np.eye(4, dtype=np.float32)
        out[:3, :4] = ext.astype(np.float32, copy=False)
        return out
    raise ValueError(f"Expected extrinsic shape (3,4) or (4,4), got {ext.shape}")


def parse_timestamp(path: str, fallback: int) -> float:
    stem = Path(path).stem
    try:
        value = float(stem)
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    return float(fallback)


def stats_for(array: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(array)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
    }


def merged_stats(arrays: Iterable[np.ndarray]) -> Optional[Dict[str, float]]:
    values: List[np.ndarray] = []
    for arr in arrays:
        finite = np.asarray(arr)[np.isfinite(arr)]
        if finite.size:
            values.append(finite.reshape(-1))
    if not values:
        return None
    merged = np.concatenate(values)
    return stats_for(merged)


def get_git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def get_inverse_error(c2w: np.ndarray, w2c: np.ndarray) -> float:
    ident = c2w @ w2c
    return float(np.max(np.abs(ident - np.eye(4, dtype=ident.dtype))))


def run_inference(args: argparse.Namespace, demo_args: argparse.Namespace) -> Tuple[Dict[str, Any], torch.Tensor, List[str]]:
    device = select_device(args.device)
    t0 = time.time()
    images, paths, _ = load_images(
        image_folder=demo_args.image_folder,
        video_path=None,
        fps=demo_args.fps,
        first_k=demo_args.first_k,
        stride=demo_args.stride,
        image_size=demo_args.image_size,
        patch_size=demo_args.patch_size,
        rotate_clockwise_90=demo_args.rotate_clockwise_90,
    )

    if args.max_frames and args.max_frames > 0:
        images = images[: args.max_frames]
        paths = paths[: args.max_frames]

    model = load_model(demo_args, device)

    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        autocast_ctx = torch.amp.autocast("cuda", dtype=dtype)
    else:
        dtype = torch.float32
        autocast_ctx = nullcontext()

    if dtype != torch.float32 and getattr(model, "aggregator", None) is not None:
        print(f"Casting aggregator to {dtype} (heads kept in fp32)")
        model.aggregator = model.aggregator.to(dtype=dtype)

    images = images.to(device)
    output_device = torch.device("cpu")
    print(f"Running streaming inference on {images.shape[0]} frames, shape={tuple(images.shape)}, dtype={dtype}")
    with torch.no_grad(), autocast_ctx:
        predictions = model.inference_streaming(
            images,
            num_scale_frames=demo_args.num_scale_frames,
            keyframe_interval=demo_args.keyframe_interval,
            output_device=output_device,
        )

    images_for_post = predictions.get("images", images)
    predictions, images_cpu = postprocess(predictions, images_for_post)
    print(f"Export inference pipeline completed in {time.time() - t0:.1f}s")
    return prediction_to_numpy(predictions), images_cpu, paths


def write_outputs(
    args: argparse.Namespace,
    demo_args: argparse.Namespace,
    predictions: Dict[str, Any],
    images_cpu: torch.Tensor,
    paths: List[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("frame_*.npz"):
        old.unlink()

    rgb = rgb_from_images(images_cpu)
    num_frames, height, width = rgb.shape[:3]
    available_fields = ["rgb", "timestamp", "frame_index"]
    unavailable_fields: Dict[str, str] = {}
    field_shapes: Dict[str, List[int]] = {"rgb": list(rgb.shape[1:])}
    depth_arrays: List[np.ndarray] = []
    depth_conf_arrays: List[np.ndarray] = []
    world_conf_arrays: List[np.ndarray] = []
    inverse_errors: List[float] = []
    translations: List[np.ndarray] = []

    sequence_predictions: Dict[str, np.ndarray] = {}
    for key, value in predictions.items():
        if isinstance(value, np.ndarray):
            sequence_predictions[key] = ensure_sequence_array(value, num_frames, key)

    depth = sequence_predictions.get("depth")
    if depth is not None:
        available_fields.append("depth")
        field_shapes["depth"] = list(depth.shape[1:])
    else:
        unavailable_fields["depth"] = "prediction dict does not contain key 'depth'"

    depth_conf = sequence_predictions.get("depth_conf")
    if depth_conf is not None:
        available_fields.append("depth_conf")
        field_shapes["depth_conf"] = list(depth_conf.shape[1:])
    else:
        unavailable_fields["depth_conf"] = "prediction dict does not contain key 'depth_conf'"

    intrinsic = sequence_predictions.get("intrinsic")
    if intrinsic is not None:
        available_fields.append("intrinsic")
        field_shapes["intrinsic"] = list(intrinsic.shape[1:])
    else:
        unavailable_fields["intrinsic"] = "postprocess did not produce key 'intrinsic'"

    extrinsic = sequence_predictions.get("extrinsic")
    if extrinsic is not None:
        available_fields.extend(["extrinsic_c2w", "extrinsic_w2c"])
        field_shapes["extrinsic_c2w"] = [4, 4]
        field_shapes["extrinsic_w2c"] = [4, 4]
    else:
        unavailable_fields["extrinsic_c2w"] = "postprocess did not produce key 'extrinsic'"
        unavailable_fields["extrinsic_w2c"] = "postprocess did not produce key 'extrinsic'"

    world_points = sequence_predictions.get("world_points")
    world_points_conf = sequence_predictions.get("world_points_conf")
    export_world_points = args.save_world_points and world_points is not None
    export_world_points_conf = args.save_world_points and world_points_conf is not None
    world_points_missing_reason = (
        "prediction dict does not contain key 'world_points'; current demo load_model "
        "constructs GCTStream without passing enable_point=True, and GCTStream defaults "
        "enable_point=False"
    )
    world_points_conf_missing_reason = (
        "prediction dict does not contain key 'world_points_conf'; it is only produced "
        "when world_points are produced"
    )

    if export_world_points:
        available_fields.append("world_points")
        field_shapes["world_points"] = list(world_points.shape[1:])
    elif args.save_world_points:
        unavailable_fields["world_points"] = world_points_missing_reason
    elif world_points is None:
        unavailable_fields["world_points"] = "not requested; " + world_points_missing_reason
    else:
        unavailable_fields["world_points"] = "prediction key is present but not requested; pass --save_world_points"

    if export_world_points_conf:
        available_fields.append("world_points_conf")
        field_shapes["world_points_conf"] = list(world_points_conf.shape[1:])
    elif args.save_world_points:
        unavailable_fields["world_points_conf"] = world_points_conf_missing_reason
    elif world_points_conf is None:
        unavailable_fields["world_points_conf"] = "not requested; " + world_points_conf_missing_reason
    else:
        unavailable_fields["world_points_conf"] = (
            "prediction key is present but not requested; pass --save_world_points"
        )

    for i in range(num_frames):
        frame: Dict[str, Any] = {
            "rgb": rgb[i],
            "timestamp": np.array(parse_timestamp(paths[i], i), dtype=np.float64),
            "frame_index": np.array(i, dtype=np.int64),
        }

        if depth is not None:
            frame_depth = depth[i]
            depth_hw = frame_depth.shape[:2]
            if depth_hw != (height, width):
                raise ValueError(f"Depth shape {frame_depth.shape} does not match RGB {(height, width, 3)}")
            frame["depth"] = frame_depth
            depth_arrays.append(frame_depth)

        if depth_conf is not None:
            frame_depth_conf = depth_conf[i]
            if frame_depth_conf.shape[:2] != (height, width):
                raise ValueError(
                    f"Depth confidence shape {frame_depth_conf.shape} does not match RGB {(height, width, 3)}"
                )
            frame["depth_conf"] = frame_depth_conf
            depth_conf_arrays.append(frame_depth_conf)

        if intrinsic is not None:
            frame["intrinsic"] = intrinsic[i]

        if extrinsic is not None:
            c2w = to_homogeneous_4x4(extrinsic[i])
            w2c = np.linalg.inv(c2w).astype(np.float32)
            if c2w.shape != (4, 4) or w2c.shape != (4, 4):
                raise ValueError("Extrinsics must be 4x4 after homogenization")
            inverse_errors.append(get_inverse_error(c2w, w2c))
            translations.append(c2w[:3, 3].astype(np.float64))
            frame["extrinsic_c2w"] = c2w
            frame["extrinsic_w2c"] = w2c

        if export_world_points:
            frame["world_points"] = world_points[i]
        if export_world_points_conf:
            frame["world_points_conf"] = world_points_conf[i]
            world_conf_arrays.append(world_points_conf[i])

        np.savez_compressed(output_dir / f"frame_{i:06d}.npz", **frame)

    depth_stats = merged_stats(depth_arrays)
    depth_conf_stats = merged_stats(depth_conf_arrays)
    world_conf_stats = merged_stats(world_conf_arrays)
    trajectory_stats = None
    if translations:
        translation_arr = np.stack(translations, axis=0)
        trajectory_stats = {
            "translation_min": translation_arr.min(axis=0).tolist(),
            "translation_max": translation_arr.max(axis=0).tolist(),
            "translation_mean": translation_arr.mean(axis=0).tolist(),
        }

    inverse_max = max(inverse_errors) if inverse_errors else None
    metadata = {
        "model_path": args.model_path,
        "image_folder": args.image_folder,
        "max_frames": args.max_frames,
        "stride": args.stride,
        "number_of_exported_frames": num_frames,
        "image_size": {"height": height, "width": width},
        "available_output_fields": available_fields,
        "unavailable_output_fields": unavailable_fields,
        "field_shapes": field_shapes,
        "extrinsic_convention": {
            "extrinsic_c2w": (
                "4x4 camera-to-world matrix derived from demo.postprocess output. "
                "demo.postprocess calls pose_encoding_to_extri_intri, whose docstring says "
                "it returns OpenCV world-to-camera, then inverts it before storing 'extrinsic'."
            ),
            "extrinsic_w2c": "4x4 inverse of extrinsic_c2w computed by this export script.",
            "camera_axes": "OpenCV convention before conversion: x-right, y-down, z-forward.",
            "scale_note": "Depth/translation scale is model-predicted; this script does not calibrate metric scale.",
        },
        "extrinsic_c2w_w2c_identity_max_abs_error": inverse_max,
        "extrinsic_c2w_w2c_is_close_identity": bool(inverse_max is not None and inverse_max < 1e-4),
        "script_git_commit": get_git_commit(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "source_paths": paths,
        "timestamp_source": "float parsed from image filename stem, otherwise sequential frame index",
        "depth_statistics": depth_stats,
        "depth_conf_statistics": depth_conf_stats,
        "world_points_conf_statistics": world_conf_stats,
        "trajectory_statistics": trajectory_stats,
        "demo_defaults": {
            "image_size": demo_args.image_size,
            "patch_size": demo_args.patch_size,
            "mode": demo_args.mode,
            "num_scale_frames": demo_args.num_scale_frames,
            "keyframe_interval": demo_args.keyframe_interval,
            "kv_cache_sliding_window": demo_args.kv_cache_sliding_window,
            "camera_num_iterations": demo_args.camera_num_iterations,
            "use_sdpa": demo_args.use_sdpa,
        },
    }

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    summary = build_summary(metadata)
    (output_dir / "export_summary.md").write_text(summary)

    return metadata, {
        "depth_stats": depth_stats,
        "depth_conf_stats": depth_conf_stats,
        "world_conf_stats": world_conf_stats,
        "trajectory_stats": trajectory_stats,
    }


def format_stats(stats: Optional[Mapping[str, Any]]) -> str:
    if not stats:
        return "unavailable"
    return ", ".join(f"{key}={value}" for key, value in stats.items())


def build_summary(metadata: Mapping[str, Any]) -> str:
    unavailable = metadata["unavailable_output_fields"]
    unavailable_lines = "\n".join(f"- {key}: {reason}" for key, reason in unavailable.items())
    field_lines = "\n".join(
        f"- {key}: {shape}" for key, shape in metadata["field_shapes"].items()
    )
    return (
        "# LingBot Frame Export Summary\n\n"
        f"## Command\n`{metadata['command']}`\n\n"
        "## Fields Exported\n"
        + "\n".join(f"- {field}" for field in metadata["available_output_fields"])
        + "\n\n"
        "## Field Shapes\n"
        f"{field_lines}\n\n"
        "## Unavailable Fields\n"
        f"{unavailable_lines or '- none'}\n\n"
        "## Depth Statistics\n"
        f"{format_stats(metadata.get('depth_statistics'))}\n\n"
        "## Confidence Statistics\n"
        f"depth_conf: {format_stats(metadata.get('depth_conf_statistics'))}\n\n"
        f"world_points_conf: {format_stats(metadata.get('world_points_conf_statistics'))}\n\n"
        "## Trajectory Statistics\n"
        f"{format_stats(metadata.get('trajectory_statistics'))}\n\n"
        "## Coordinate Convention Notes\n"
        f"- {metadata['extrinsic_convention']['extrinsic_c2w']}\n"
        f"- {metadata['extrinsic_convention']['extrinsic_w2c']}\n"
        f"- {metadata['extrinsic_convention']['camera_axes']}\n"
        f"- {metadata['extrinsic_convention']['scale_note']}\n"
        f"- c2w @ w2c identity max abs error: "
        f"{metadata['extrinsic_c2w_w2c_identity_max_abs_error']}\n"
    )


def main() -> None:
    args = parse_args()
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max_frames must be >= 1")

    demo_args = build_demo_args(args)
    predictions, images_cpu, paths = run_inference(args, demo_args)
    metadata, stats = write_outputs(args, demo_args, predictions, images_cpu, paths)

    print(f"Exported {metadata['number_of_exported_frames']} frame NPZ files to {args.output_dir}")
    print(f"Available fields: {', '.join(metadata['available_output_fields'])}")
    print(f"Unavailable fields: {metadata['unavailable_output_fields']}")
    print(f"Depth stats: {format_stats(stats['depth_stats'])}")
    print(f"Depth confidence stats: {format_stats(stats['depth_conf_stats'])}")
    print(f"World-points confidence stats: {format_stats(stats['world_conf_stats'])}")
    print(f"Trajectory stats: {format_stats(stats['trajectory_stats'])}")
    print(
        "Extrinsic inverse max abs error: "
        f"{metadata['extrinsic_c2w_w2c_identity_max_abs_error']}"
    )


if __name__ == "__main__":
    main()
