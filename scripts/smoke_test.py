"""Real end-to-end smoke test for the Maxine VFX runtime.

Nothing is simulated: the script loads NVVideoEffects.dll through the same
backend used by the ComfyUI nodes, runs frames and records whatever the SDK
actually returns. Failures are recorded as evidence, not converted into a
passing result.

Usage (Python embedded do ComfyUI):
    python.exe scripts/smoke_test.py
    python.exe scripts/smoke_test.py --all --width 320 --height 180
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maxine_backend import (  # noqa: E402
    MaxineError,
    backend_status,
    close_backend,
    get_backend,
)


def make_frame(width: int, height: int) -> np.ndarray:
    """Deterministic RGBA8 frame with gradients and hard edges."""

    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    rgb = np.stack(
        [
            xx,
            yy,
            0.5 * (np.sin(xx * 12.0) * np.cos(yy * 9.0) + 1.0),
        ],
        axis=-1,
    )
    # Hard-edged square: catches filters that only blur or shift the image.
    rgb[height // 4 : height // 2, width // 4 : width // 2] = (1.0, 1.0, 1.0)
    frame = np.empty((height, width, 4), dtype=np.uint8)
    frame[..., :3] = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    frame[..., 3] = 255
    return frame


def save_png(path: Path, rgba: np.ndarray) -> str:
    """Save with Pillow when available, otherwise write a binary PPM."""

    try:
        from PIL import Image

        Image.fromarray(rgba, mode="RGBA").save(path)
        return str(path)
    except ImportError:
        fallback = path.with_suffix(".ppm")
        with fallback.open("wb") as handle:
            handle.write(f"P6\n{rgba.shape[1]} {rgba.shape[0]}\n255\n".encode("ascii"))
            handle.write(np.ascontiguousarray(rgba[..., :3]).tobytes())
        return str(fallback)


def run_case(backend, name: str, effect: str, frame: np.ndarray, scale: int, mode=None, strength=None):
    height, width = frame.shape[:2]
    started = time.perf_counter()
    output = backend.run(
        effect,
        frame,
        width * scale,
        height * scale,
        strength=strength,
        mode=mode,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    checks = {
        "shape": list(output.shape) == [height * scale, width * scale, 4],
        "dtype": str(output.dtype) == "uint8",
        "alpha_opaque": bool(np.all(output[..., 3] == 255)),
        "not_blank": bool(output[..., :3].std() > 1.0),
    }
    result = {
        "case": name,
        "effect": effect,
        "mode": mode,
        "strength": strength,
        "scale": scale,
        "input": [width, height],
        "output": [int(output.shape[1]), int(output.shape[0])],
        "first_call_ms": round(elapsed_ms, 3),
        "checks": checks,
        "passed": all(checks.values()),
    }
    return result, output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument(
        "--all",
        action="store_true",
        help="also run SuperRes (mode 1) and ArtifactReduction (mode 0)",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "smoke")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    status = backend_status()
    report = {
        "timestamp_utc": stamp,
        "command": " ".join(sys.argv),
        "sdk": status,
        "cases": [],
        "notes": "Real SDK execution. No simulated results.",
    }

    if not status.get("installed"):
        print("Maxine SDK not found:")
        print(json.dumps(status, indent=2))
        report["fatal"] = "sdk_not_installed"
        (ROOT / "reports" / f"smoke-{stamp}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return 2

    frame = make_frame(args.width, args.height)
    backend = get_backend()
    exit_code = 0
    cases = [("upscale", "Upscale", args.scale, None, 0.4)]
    if args.all:
        cases.append(("super_res", "super_res", args.scale, 1, None))
        cases.append(("artifact_reduction", "artifact_reduction", 1, 0, None))

    for name, effect, scale, mode, strength in cases:
        try:
            result, output = run_case(
                backend, name, effect, frame, scale, mode=mode, strength=strength
            )
            report["cases"].append(result)
            report[f"{name}_image"] = save_png(args.out_dir / f"{name}-{stamp}.png", output)
            print(f"{name}: {json.dumps(result, indent=2)}")
            if not result["passed"]:
                exit_code = 1
        except MaxineError as exc:
            report["cases"].append({"case": name, "error": str(exc), "passed": False})
            print(f"{name} FAILED: {exc}")
            exit_code = 1
        except Exception as exc:  # ctypes/OS errors must be visible, never hidden
            report["cases"].append(
                {"case": name, "error": f"{type(exc).__name__}: {exc}", "passed": False}
            )
            print(f"{name} CRASHED: {type(exc).__name__}: {exc}")
            exit_code = 1

    report["input_image"] = save_png(args.out_dir / f"input-{stamp}.png", frame)
    report["sdk_after_run"] = backend.status()
    close_backend()
    path = ROOT / "reports" / f"smoke-{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
