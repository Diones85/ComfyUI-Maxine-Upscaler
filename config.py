"""Configuration and Maxine VFX SDK discovery.

Nothing in this module loads a DLL. It only resolves paths and settings so the
ComfyUI import stays cheap and safe when the SDK is absent.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXTENSION_DIR = Path(__file__).resolve().parent
CONFIG_FILENAMES = ("config.json", "config.local.json")
ENV_CONFIG = "COMFYUI_MAXINE_CONFIG"
ENV_SDK_ROOT = "MAXINE_SDK_ROOT"
ENV_VFX_PATH = "NV_VIDEO_EFFECTS_PATH"

# Feature identifiers published on NGC.
FEATURE_UPSCALE = "nvvfxupscale"
FEATURE_VIDEOSUPERRES = "nvvfxvideosuperres"

_SUPPORTED_FEATURES = (FEATURE_UPSCALE, FEATURE_VIDEOSUPERRES)


@dataclass
class SdkLayout:
    """Resolved on-disk layout of a Maxine VFX SDK installation."""

    root: Path
    bin_dir: Path
    model_dir: Path | None
    include_dir: Path | None
    feature_bins: list[Path] = field(default_factory=list)
    features: list[str] = field(default_factory=list)

    @property
    def main_dll(self) -> Path:
        return self.bin_dir / "NVVideoEffects.dll"

    def describe(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "bin_dir": str(self.bin_dir),
            "main_dll": str(self.main_dll),
            "main_dll_exists": self.main_dll.is_file(),
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "include_dir": str(self.include_dir) if self.include_dir else None,
            "feature_bins": [str(p) for p in self.feature_bins],
            "features": list(self.features),
        }


@dataclass
class Config:
    sdk_root: Path | None = None
    model_dir: Path | None = None
    gpu_device: int = 0
    backend: str = "auto"
    log_level: str = "warning"
    enable_artifact_reduction: bool = False
    artifact_reduction_effect: str = "Artifact Reduction"
    max_cached_sessions: int = 1


def _candidate_config_paths() -> list[Path]:
    paths: list[Path] = []
    env_path = os.environ.get(ENV_CONFIG)
    if env_path:
        paths.append(Path(env_path).expanduser())
    for name in CONFIG_FILENAMES:
        paths.append(EXTENSION_DIR / name)
    return paths


def load_config(path: Path | None = None) -> Config:
    """Load local configuration, falling back to environment variables."""

    config = Config()

    candidates = [path] if path else _candidate_config_paths()
    data: dict[str, Any] = {}
    for candidate in candidates:
        if candidate and candidate.is_file():
            with candidate.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            break

    sdk_root = data.get("sdk_root")
    if not sdk_root:
        sdk_root = os.environ.get(ENV_SDK_ROOT)
    if sdk_root:
        config.sdk_root = Path(sdk_root).expanduser()

    model_dir = data.get("model_dir")
    if model_dir:
        config.model_dir = Path(model_dir).expanduser()

    config.gpu_device = int(data.get("gpu_device", config.gpu_device))
    config.backend = str(data.get("backend", config.backend)).lower()
    config.log_level = str(data.get("log_level", config.log_level)).lower()

    experimental = data.get("experimental", {}) or {}
    config.enable_artifact_reduction = bool(
        experimental.get("artifact_reduction", config.enable_artifact_reduction)
    )
    config.artifact_reduction_effect = str(
        experimental.get("artifact_reduction_effect", config.artifact_reduction_effect)
    )
    config.max_cached_sessions = int(
        data.get("max_cached_sessions", config.max_cached_sessions)
    )
    return config


def _looks_like_sdk_root(path: Path) -> bool:
    if not path or not path.is_dir():
        return False
    if (path / "bin" / "NVVideoEffects.dll").is_file():
        return True
    if (path / "NVVideoEffects.dll").is_file():
        return True
    return False


def _current_session_hints() -> list[Path]:
    """Points at the running extension: useful for a bundled ``sdk`` folder."""

    hints = [EXTENSION_DIR / "sdk", EXTENSION_DIR / "third_party" / "maxine"]
    return [p for p in hints if p.is_dir()]


def _default_roots() -> list[Path]:
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    roots = [
        Path(program_files) / "NVIDIA Corporation" / "NVIDIA Video Effects",
        Path(r"C:\Program Files\NVIDIA Corporation\Maxine"),
        Path(r"C:\Program Files\NVIDIA Corporation\NVIDIA Maxine"),
        Path(r"C:\ProgramData\NVIDIA Corporation\Maxine"),
        Path(r"D:\SDKs\Maxine"),
    ]
    return [p for p in roots if p.is_dir()]


def _find_sdk_root_in(root: Path, max_depth: int = 3) -> Path | None:
    """Bounded search for NVVideoEffects.dll below ``root``."""

    root = root.expanduser()
    if _looks_like_sdk_root(root):
        return root
    try:
        for current, dirnames, filenames in os.walk(root):
            depth = len(Path(current).relative_to(root).parts)
            if depth >= max_depth:
                dirnames[:] = []
            if "NVVideoEffects.dll" in filenames:
                return Path(current)
    except OSError:
        return None
    return None


def find_sdk_root(config: Config | None = None) -> Path | None:
    config = config or load_config()
    searched: list[Path] = []

    def try_root(candidate: Path | None) -> Path | None:
        if candidate is None:
            return None
        searched.append(candidate)
        return _find_sdk_root_in(candidate)

    for candidate in (
        config.sdk_root,
        Path(os.environ[ENV_SDK_ROOT]).expanduser() if os.environ.get(ENV_SDK_ROOT) else None,
        Path(os.environ[ENV_VFX_PATH]).expanduser() if os.environ.get(ENV_VFX_PATH) else None,
    ):
        found = try_root(candidate)
        if found:
            return found

    for candidate in _current_session_hints():
        found = try_root(candidate)
        if found:
            return found

    for candidate in _default_roots():
        if _looks_like_sdk_root(candidate):
            return candidate
        found = try_root(candidate, max_depth=2)
        if found:
            return found

    return None


def resolve_layout(root: Path, config: Config | None = None) -> SdkLayout:
    config = config or load_config()
    root = root.expanduser().resolve()

    bin_dir = root / "bin"
    if not bin_dir.is_dir() and (root / "NVVideoEffects.dll").is_file():
        bin_dir = root

    include_dir = None
    for candidate in (root / "include", root / "nvvfx" / "include"):
        if (candidate / "nvVideoEffects.h").is_file():
            include_dir = candidate
            break

    feature_bins: list[Path] = []
    features: list[str] = []
    features_root = root / "features"
    if features_root.is_dir():
        for entry in sorted(features_root.iterdir()):
            if not entry.is_dir():
                continue
            features.append(entry.name)
            feature_bin = entry / "bin"
            if feature_bin.is_dir():
                feature_bins.append(feature_bin)

    model_dir = None
    candidates = []
    if config.model_dir:
        candidates.append(config.model_dir)
    candidates.extend(
        [
            bin_dir / "models",
            root / "models",
            *(root / "features" / name / "models" for name in features),
        ]
    )
    for candidate in candidates:
        if candidate and candidate.is_dir():
            model_dir = candidate
            break

    return SdkLayout(
        root=root,
        bin_dir=bin_dir,
        model_dir=model_dir,
        include_dir=include_dir,
        feature_bins=feature_bins,
        features=features,
    )


def available_features(layout: SdkLayout) -> dict[str, bool]:
    """Best-effort feature presence report based on directories and models."""

    names = {name.lower() for name in layout.features}
    for feature_bin in layout.feature_bins:
        names.add(feature_bin.parent.name.lower())

    result = {}
    for feature in _SUPPORTED_FEATURES:
        direct = feature in names
        model_hint = False
        if layout.model_dir and layout.model_dir.is_dir():
            model_hint = any(
                feature in entry.name.lower() for entry in layout.model_dir.iterdir()
            )
        result[feature] = bool(direct or model_hint)
    return result


def sdk_status(config: Config | None = None) -> dict[str, Any]:
    """Human-readable status without importing torch or loading any DLL."""

    config = config or load_config()
    root = find_sdk_root(config)
    if not root:
        return {
            "installed": False,
            "sdk_root": None,
            "hint": (
                "Maxine VFX SDK not found. Install the public NVIDIA Video Effects "
                "runtime, or install the VFX SDK Core and its feature packs, then "
                "set MAXINE_SDK_ROOT to the installation folder."
            ),
        }
    layout = resolve_layout(root, config)
    return {
        "installed": layout.main_dll.is_file(),
        "sdk_root": str(layout.root),
        **layout.describe(),
        "features_available": available_features(layout),
    }
