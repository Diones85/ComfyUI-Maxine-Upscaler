"""Run the ComfyUI nodes with real IMAGE tensors and the real Maxine runtime.

This exercises the same path as ComfyUI: ``torch.Tensor`` [B,H,W,3] in,
``torch.Tensor`` [B,H,W,3] out. It checks batch handling, frame order, channel
order and output range. Failures are recorded, never converted into a pass.

Usage:
    python.exe scripts/node_smoke_test.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nodes  # noqa: E402
from maxine_backend import close_backend  # noqa: E402
from scripts.smoke_test import make_frame, save_png  # noqa: E402


def make_batch(width: int, height: int) -> tuple[torch.Tensor, np.ndarray]:
    """Two frames with distinct channel signatures to prove frame order."""

    red = make_frame(width, height).copy()
    red[..., 0] = 255
    red[..., 1] = 32
    red[..., 2] = 32

    blue = make_frame(width, height).copy()
    blue[..., 0] = 32
    blue[..., 1] = 32
    blue[..., 2] = 255

    rgba = np.stack([red, blue], axis=0)
    tensor = torch.from_numpy(rgba[..., :3]).to(torch.float32).div_(255.0)
    return tensor, rgba


def channel_means(tensor: torch.Tensor) -> list[float]:
    means = tensor.mean(dim=(0, 1))
    return [float(m.item()) for m in means]


def common_checks(output, batch: int, height: int, width: int) -> dict[str, bool]:
    return {
        "type": isinstance(output, torch.Tensor),
        "shape": tuple(output.shape) == (batch, height, width, 3),
        "dtype": output.dtype is torch.float32,
        "cpu": output.device.type == "cpu",
        "finite": bool(torch.isfinite(output).all()),
        "range": bool(output.min() >= 0.0 and output.max() <= 1.0),
        "not_blank": float(output.std()) > 0.01,
    }


def first_frame_is_red(output: torch.Tensor) -> bool:
    first = channel_means(output[0])
    second = channel_means(output[1])
    return first[0] > first[2] and second[2] > second[0]


def run_case(name: str, function, *, size: tuple[int, int], scale: int) -> dict:
    width, height = size
    tensor, _rgba = make_batch(width, height)
    started = time.perf_counter()
    result = function(tensor)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    output = result[0] if isinstance(result, tuple) else result
    checks = common_checks(output, 2, height * scale, width * scale)
    checks["frame_order_and_channels"] = first_frame_is_red(output)
    return {
        "case": name,
        "input": [width, height],
        "output": list(output.shape),
        "elapsed_ms": round(elapsed_ms, 3),
        "channel_means_frame0": channel_means(output[0]),
        "channel_means_frame1": channel_means(output[1]),
        "checks": checks,
        "passed": all(checks.values()),
        "output_tensor": output,
    }


def save_tensor(path: Path, tensor: torch.Tensor) -> str:
    rgba = np.empty((*tensor.shape[1:3], 4), dtype=np.uint8)
    rgb = tensor[0].mul(255.0).round().clamp(0, 255).to(torch.uint8).numpy()
    rgba[..., :3] = rgb
    rgba[..., 3] = 255
    return save_png(path, rgba)


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "reports" / "nodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp_utc": stamp,
        "notes": "Real torch IMAGE tensors through the ComfyUI node classes.",
        "cases": [],
    }
    exit_code = 0

    cases = [
        (
            "MaxineFastUpscale",
            "upscale",
            lambda tensor: nodes.MaxineFastUpscale().upscale(tensor, "2x", 0.4),
            (192, 108),
            2,
        ),
        (
            "MaxineSuperResolution",
            "super_resolution",
            lambda tensor: nodes.MaxineSuperResolution().super_resolution(
                tensor, "2x", "1"
            ),
            (128, 96),
            2,
        ),
        (
            "MaxineArtifactReduction",
            "artifact_reduction",
            lambda tensor: nodes.MaxineArtifactReduction().artifact_reduction(
                tensor, "0"
            ),
            (320, 180),
            1,
        ),
    ]

    try:
        for label, name, function, size, scale in cases:
            try:
                result = run_case(label, function, size=size, scale=scale)
                output = result.pop("output_tensor")
                result["image"] = save_tensor(
                    out_dir / f"{name}-{stamp}.png", output
                )
            except Exception as exc:  # noqa: BLE001 - real failure is evidence
                result = {
                    "case": label,
                    "error": f"{type(exc).__name__}: {exc}",
                    "passed": False,
                }
                exit_code = 1
            report["cases"].append(result)
            print(json.dumps(result, indent=2))
            if not result.get("passed"):
                exit_code = 1
    finally:
        close_backend()

    path = ROOT / "reports" / f"node-smoke-{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
