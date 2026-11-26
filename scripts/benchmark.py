"""Fair, repeatable latency harness for the Maxine nodes vs Real-ESRGAN.

Both back ends receive the same CPU ``torch.Tensor`` image in ComfyUI format
``[1,H,W,3]`` and return a CPU ``torch.Tensor`` in the same format. Timing covers
the whole call: host tensor in, host tensor out, including the RGBA/BGR
conversion and device transfers. The first call is recorded separately as cold
start; the reported median comes from N measured repeats after warmup.

CSV, JSON and Markdown contain measured values only. A missing SDK or model is
reported as a failed row, never as a fabricated time.

Usage:
    python.exe scripts/benchmark.py --width 1280 --height 720 --repeats 3 \
      --real-esrgan-model "...\\RealESRGAN_x2.pth"
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import sdk_status  # noqa: E402
from maxine_backend import MaxineError  # noqa: E402

DEFAULT_OUTPUT = ROOT / "reports"


def make_image(width: int, height: int, seed: int = 1234) -> np.ndarray:
    """Deterministic image with gradients, edges and mild noise."""

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    red = x / max(1, width - 1)
    green = y / max(1, height - 1)
    blue = ((x // 32 + y // 32) % 2).astype(np.float32) * 0.25 + 0.5
    image = np.stack([red, green, blue], axis=-1).astype(np.float32)
    image += rng.normal(0.0, 0.01, image.shape).astype(np.float32)
    return np.clip(image, 0.0, 1.0)


def to_rgba(image: np.ndarray) -> np.ndarray:
    """Legacy helper used by tests; the benchmark uses tensors now."""

    rgb = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
    return np.concatenate([rgb, alpha], axis=2)


def to_tensor(image: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).to(torch.float32)


def synchronize() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def measure(function, warmup: int, repeats: int) -> tuple[list[float], object, float]:
    """Measure cold start, then warmup, then the requested repeats."""

    result = None
    synchronize()
    started = time.perf_counter()
    result = function()
    synchronize()
    cold_ms = (time.perf_counter() - started) * 1000.0

    for _ in range(max(0, warmup)):
        result = function()

    samples: list[float] = []
    for _ in range(repeats):
        synchronize()
        started = time.perf_counter()
        result = function()
        synchronize()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples, result, cold_ms


def summarize(samples: list[float]) -> dict[str, float]:
    median = statistics.median(samples)
    return {
        "median_ms": median,
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "fps": 1000.0 / median if median > 0 else 0.0,
    }


def check_shape(result, expected: tuple[int, int, int, int]) -> None:
    shape = tuple(result.shape) if result is not None else None
    if shape != expected:
        raise RuntimeError(f"unexpected output shape: {shape}, expected {expected}")


def run_maxine(args, effect: str) -> dict:
    import nodes

    image = make_image(args.width, args.height)
    tensor = to_tensor(image)
    if effect == "upscale":
        node = nodes.MaxineFastUpscale()
        call = lambda: node.upscale(tensor, "2x", args.strength)[0]
        backend_name = "maxine_upscale_2x"
        notes = f"node IMAGE path, scale=2x, strength={args.strength:.2f}"
    elif effect == "super_res":
        node = nodes.MaxineSuperResolution()
        call = lambda: node.super_resolution(tensor, "2x", "1")[0]
        backend_name = "maxine_super_resolution_2x"
        notes = "node IMAGE path, scale=2x, mode=1"
    else:
        raise ValueError(f"unsupported Maxine effect: {effect}")

    row = {
        "backend": backend_name,
        "scale": 2,
        "status": "failed",
        "notes": notes,
        "samples_ms": [],
    }
    try:
        samples, result, cold_ms = measure(call, args.warmup, args.repeats)
        check_shape(result, (1, args.height * 2, args.width * 2, 3))
        row.update(
            {
                "status": "ok",
                "cold_start_ms": cold_ms,
                "samples_ms": samples,
                **summarize(samples),
            }
        )
    except MaxineError as exc:
        row["notes"] = f"{notes}; MaxineError: {exc}"
    except Exception as exc:  # noqa: BLE001 - report the real failure
        row["notes"] = f"{notes}; {type(exc).__name__}: {exc}"
    return row


def run_real_esrgan(args) -> dict:
    row = {
        "backend": "real_esrgan_x2",
        "scale": 2,
        "status": "skipped",
        "notes": "",
        "samples_ms": [],
    }
    if not args.real_esrgan_model:
        row["notes"] = "pass --real-esrgan-model to enable"
        return row
    model_path = Path(args.real_esrgan_model)
    if not model_path.is_file():
        row["status"] = "failed"
        row["notes"] = f"model not found: {model_path}"
        return row

    try:
        import torch
        from spandrel import ModelLoader

        torch.cuda.empty_cache()
        device = torch.device(f"cuda:{args.gpu}")
        load_started = time.perf_counter()
        descriptor = ModelLoader().load_from_file(str(model_path)).eval()
        descriptor.to(device)
        synchronize()
        load_ms = (time.perf_counter() - load_started) * 1000.0

        image = make_image(args.width, args.height)
        tensor = to_tensor(image).permute(0, 3, 1, 2).contiguous()

        def call():
            with torch.inference_mode():
                gpu_tensor = tensor.to(device=device, dtype=torch.float32)
                output = descriptor(gpu_tensor)
                return output.permute(0, 2, 3, 1).float().cpu().contiguous()

        samples, result, cold_ms = measure(call, args.warmup, args.repeats)
        check_shape(result, (1, args.height * 2, args.width * 2, 3))
        row.update(
            {
                "status": "ok",
                "cold_start_ms": cold_ms,
                "load_ms": load_ms,
                "notes": (
                    "spandrel "
                    f"{getattr(__import__('spandrel'), '__version__', '?')}; "
                    "host tensor in/out"
                ),
                "samples_ms": samples,
                **summarize(samples),
            }
        )
    except Exception as exc:  # noqa: BLE001 - report the real failure
        row["status"] = "failed"
        row["notes"] = f"{type(exc).__name__}: {exc}"
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    return row


def add_comparisons(rows: list[dict]) -> None:
    baseline = next(
        (row for row in rows if row["backend"] == "real_esrgan_x2"
         and row["status"] == "ok"),
        None,
    )
    if baseline is None:
        return
    base_ms = baseline["median_ms"]
    for row in rows:
        if row is baseline or row["status"] != "ok":
            continue
        speedup = base_ms / row["median_ms"]
        row["speedup_vs_real_esrgan"] = speedup
        row["time_saved_pct"] = (1.0 - row["median_ms"] / base_ms) * 100.0


def write_reports(rows: list[dict], args) -> tuple[Path, Path, Path]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = args.output_dir / f"benchmark-{stamp}"
    csv_path = base.with_suffix(".csv")
    json_path = base.with_suffix(".json")
    markdown_path = base.with_suffix(".md")

    fields = [
        "backend",
        "status",
        "scale",
        "cold_start_ms",
        "load_ms",
        "median_ms",
        "mean_ms",
        "min_ms",
        "max_ms",
        "stdev_ms",
        "fps",
        "speedup_vs_real_esrgan",
        "time_saved_pct",
        "notes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    payload = {
        "generated_at": stamp,
        "environment": {
            "width": args.width,
            "height": args.height,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "gpu": args.gpu,
            "maxine_strength": args.strength,
            "input_contract": "CPU torch.Tensor [1,H,W,3] -> CPU torch.Tensor [1,2H,2W,3]",
            "max_cached_sessions": 1,
            "real_esrgan_model": args.real_esrgan_model,
            "sdk": sdk_status(),
        },
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Benchmark Maxine vs Real-ESRGAN",
        "",
        f"- Data: {stamp}",
        f"- Entrada: {args.width}x{args.height}, saída 2x",
        f"- Repetições medidas: {args.repeats} (aquecimento: {args.warmup})",
        "- Contrato: tensor CPU [1,H,W,3] -> tensor CPU [1,2H,2W,3]",
        "- Tempo: chamada completa, incluindo conversões e transferências",
        "- Estatística: mediana; inicialização fria medida separadamente",
        "",
        "| Backend | Status | Frio (ms) | Mediana (ms) | FPS | Speedup | Economia | Notas |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        median = row.get("median_ms")
        cold = row.get("cold_start_ms")
        speedup = row.get("speedup_vs_real_esrgan")
        saved = row.get("time_saved_pct")
        lines.append(
            "| {backend} | {status} | {cold} | {median} | {fps} | {speedup} | {saved} | {notes} |".format(
                backend=row["backend"],
                status=row["status"],
                cold="—" if cold is None else f"{cold:.2f}",
                median="—" if median is None else f"{median:.2f}",
                fps="—" if median is None else f"{row['fps']:.2f}",
                speedup="—" if speedup is None else f"{speedup:.2f}x",
                saved="—" if saved is None else f"{saved:.1f}%",
                notes=row.get("notes", "").replace("|", "/"),
            )
        )
    lines.extend(
        [
            "",
            "Speedup = mediana Real-ESRGAN / mediana Maxine. Economia =",
            "(1 - mediana Maxine / mediana Real-ESRGAN) * 100.",
            "Linhas `failed` ou `skipped` não entram na comparação de desempenho.",
            "A qualidade visual não é medida por este script.",
            "",
        ]
    )
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, json_path, markdown_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--strength", type=float, default=0.4)
    parser.add_argument("--sdk-root", default=None)
    parser.add_argument("--real-esrgan-model", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.width < 90 or args.height < 90:
        parser.error("input must be at least 90x90")
    if args.sdk_root:
        import os

        os.environ["MAXINE_SDK_ROOT"] = args.sdk_root

    rows = [run_maxine(args, "upscale"), run_maxine(args, "super_res")]
    rows.append(run_real_esrgan(args))
    add_comparisons(rows)
    csv_path, json_path, markdown_path = write_reports(rows, args)
    for row in rows:
        print(
            "{backend}: {status} {median}".format(
                backend=row["backend"],
                status=row["status"],
                median=(
                    "—" if row.get("median_ms") is None else f"{row['median_ms']:.2f} ms"
                ),
            )
        )
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {markdown_path}")
    return 0 if all(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
