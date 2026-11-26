"""Isolate the ArtifactReduction TRT load failure on the installed runtime.

Tries both documented modes and two frame sizes, printing the real SDK status
for each combination. Used to decide whether the filter can be exposed at all.

Usage:
    python.exe scripts/probe_artifact_reduction.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maxine_backend import close_backend, get_backend  # noqa: E402
from scripts.smoke_test import make_frame  # noqa: E402


def main() -> int:
    backend = get_backend()
    results = []
    try:
        # Size sweep to find the real TRT profile minimum, then both modes.
        # 128x96 fails and 160x90 works, so the profile minimum is probably the
        # documented 90p frame (160x90), i.e. width >= 160. Verify that boundary.
        sweep = [
            (128, 96),
            (128, 128),
            (160, 128),
            (160, 90),
            (192, 90),
            (320, 180),
        ]
        for width, height in sweep:
            frame = make_frame(width, height)
            for mode in ((0, 1) if (width, height) == (320, 180) else (0,)):
                try:
                    output = backend.run(
                        "artifact_reduction", frame, width, height, mode=mode
                    )
                    entry = {
                        "size": [width, height],
                        "mode": mode,
                        "ok": True,
                        "shape": list(output.shape),
                        "std": float(output[..., :3].std()),
                    }
                except Exception as exc:
                    entry = {
                        "size": [width, height],
                        "mode": mode,
                        "ok": False,
                        "error": str(exc),
                    }
                results.append(entry)
                print(json.dumps(entry))
    finally:
        close_backend()

    path = ROOT / "reports" / "probe-artifact-reduction.json"
    path.write_text(
        json.dumps(
            {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "results": results},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
