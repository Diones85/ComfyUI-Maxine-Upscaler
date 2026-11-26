"""Enumerate the effects the installed Maxine runtime really accepts.

Only NvVFX_CreateEffect / NvVFX_DestroyEffect are called: no model load, no
inference, no CUDA buffers. The result tells us which selector strings exist in
this specific runtime version, which is exactly what varies between SDK releases.

Usage:
    python.exe scripts/probe_runtime.py
"""

from __future__ import annotations

import ctypes
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import find_sdk_root, load_config, resolve_layout  # noqa: E402
from maxine_backend import NVCV_SUCCESS, _error_text, _load_libraries  # noqa: E402

# Candidate selectors seen in public headers, samples and documentation across
# SDK generations. They are probed, never assumed to exist.
CANDIDATES = (
    "Upscale",
    "SuperRes",
    "Super Res",
    "Video Super Res",
    "VideoSuperRes",
    "ArtifactReduction",
    "Artifact Reduction",
    "Denoising",
    "Green Screen",
    "Background Blur",
    "Transfer",
)


def main() -> int:
    config = load_config()
    root = find_sdk_root(config)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sdk_root": str(root) if root else None,
        "effects": [],
    }
    if root is None:
        print("SDK root not found")
        return 2

    layout = resolve_layout(root, config)
    report["layout"] = layout.describe()
    libs = _load_libraries(config, root)
    report["runtime_version"] = libs.version
    print(f"Runtime {libs.version} at {layout.bin_dir}")
    print(f"Model dir: {layout.model_dir}")

    for selector in CANDIDATES:
        handle = ctypes.c_void_p()
        code = libs.create_effect(selector.encode("ascii"), ctypes.byref(handle))
        ok = code == NVCV_SUCCESS and bool(handle.value)
        entry = {
            "selector": selector,
            "created": ok,
            "status_code": int(code),
            "status": _error_text(libs, code),
        }
        if ok:
            libs.destroy_effect(handle)  # returns void
            entry["destroyed"] = True
        report["effects"].append(entry)
        print(f"  {selector!r}: created={ok} ({entry['status']})")

    path = ROOT / "reports" / "probe-runtime.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
