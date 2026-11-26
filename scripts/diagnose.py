#!/usr/bin/env python
"""Environment diagnostics for ComfyUI-Maxine-Upscaler.

Read-only. Produces a JSON report (no secrets) describing the host, the
ComfyUI installation, the Python/PyTorch runtime, the NVIDIA GPU, the
native toolchain and any locally installed NVIDIA Maxine VFX SDK.

Usage (always use the Python executable of the ComfyUI process):

    python scripts/diagnose.py
    python scripts/diagnose.py --json reports/environment.json
    python scripts/diagnose.py --comfy-root "D:\\ComfyUI_windows_portable\\ComfyUI"
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPORT_VERSION = "1.0"

MAXINE_ENV_VARS = ("MAXINE_SDK_ROOT", "NV_VFX_SDK_ROOT", "NVVFX_SDK_ROOT")

MAXINE_CANDIDATE_ROOTS = (
    r"C:\Program Files\NVIDIA Corporation\NVIDIA Video Effects",
    r"C:\Program Files\NVIDIA Corporation\Maxine",
    r"C:\Program Files\NVIDIA Corporation\NVIDIA Maxine",
    r"C:\ProgramData\NVIDIA Corporation\Maxine",
    r"C:\ProgramData\NVIDIA Corporation\NVIDIA Video Effects",
    r"C:\Maxine",
    r"D:\SDKs\Maxine",
    r"D:\SDKs\Maxine-VFX-SDK",
)

# DLL/feature name fragments used by the Maxine VFX distributions we know about.
MAXINE_DLL_PATTERNS = (
    "*nvvfx*.dll",
    "NvVFX*.dll",
    "nvngx_*.dll",
    "nvcv*.dll",
    "*maxine*.dll",
)

MAXINE_MODEL_PATTERNS = (
    "*nvvfx*",
    "*.trtpkg",
    "*.onnx",
    "*.engine",
)


def _run(cmd: list[str], timeout: int = 30) -> dict:
    """Run a command without a shell and capture a compact result."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "").strip(),
            "stderr": (proc.stderr or "").strip(),
        }
    except FileNotFoundError:
        return {"cmd": cmd, "returncode": None, "error": "not found"}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "returncode": None, "error": "timeout"}
    except OSError as exc:  # pragma: no cover - platform specific
        return {"cmd": cmd, "returncode": None, "error": str(exc)}


def _total_ram_bytes() -> int | None:
    if os.name != "nt":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)  # type: ignore[return-value]


def collect_system() -> dict:
    ram = _total_ram_bytes()
    return {
        "os": platform.platform(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "ram_total_bytes": ram[0] if isinstance(ram, tuple) else None,
        "ram_available_bytes": ram[1] if isinstance(ram, tuple) else None,
        "cpu_count": os.cpu_count(),
    }


def collect_python() -> dict:
    info = {
        "executable": sys.executable,
        "version": sys.version,
        "is_embedded": bool(getattr(sys, "frozen", False))
        or "python_embeded" in sys.executable.replace("\\", "/").lower(),
        "prefix": sys.prefix,
    }
    try:
        import torch  # noqa: F401

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            devices = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_bytes": int(props.total_memory),
                        "major": props.major,
                        "minor": props.minor,
                        "compute_capability": f"{props.major}.{props.minor}",
                        "multi_processor_count": props.multi_processor_count,
                    }
                )
            info["devices"] = devices
    except Exception as exc:  # pragma: no cover - environment dependent
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info


def collect_nvidia_smi() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        for candidate in (
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ):
            if os.path.isfile(candidate):
                exe = candidate
                break
    if not exe:
        return {"available": False, "reason": "nvidia-smi not found"}

    query = _run(
        [
            exe,
            "--query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu,compute_cap",
            "--format=csv,noheader",
        ]
    )
    return {
        "available": query.get("returncode") == 0,
        "executable": exe,
        "query": query.get("stdout") or query.get("stderr") or query.get("error"),
    }


def detect_comfy_roots(explicit: str | None) -> list[str]:
    roots: list[str] = []
    if explicit:
        roots.append(str(Path(explicit).expanduser().resolve()))
    for env_name in ("COMFYUI_ROOT", "COMFYUI_PATH"):
        value = os.environ.get(env_name)
        if value:
            roots.append(str(Path(value).expanduser()))
    # Walk up from this script: <root>/scripts/diagnose.py -> <project>/..
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "custom_nodes"
        if candidate.is_dir():
            roots.append(str(parent))
            break
    guesses = [
        r"C:\Users\dione\Downloads\ComfyUI_windows_portable\ComfyUI",
        r"D:\ComfyUI_windows_portable\ComfyUI",
        r"C:\ComfyUI\ComfyUI",
        r"C:\ComfyUI",
        r"D:\ComfyUI",
    ]
    roots.extend(guesses)

    seen: set[str] = set()
    unique = []
    for root in roots:
        key = os.path.normcase(os.path.abspath(root))
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


def collect_comfyui(explicit: str | None) -> dict:
    result = {"candidates": [], "detected_root": None, "version": None}
    for root in detect_comfy_roots(explicit):
        path = Path(root)
        main_py = path / "main.py"
        custom_nodes = path / "custom_nodes"
        exists = main_py.is_file()
        entry = {
            "root": str(path),
            "exists": path.is_dir(),
            "has_main_py": exists,
            "has_custom_nodes": custom_nodes.is_dir(),
        }
        if exists:
            try:
                entry["main_py_size"] = main_py.stat().st_size
            except OSError:
                pass
            version_file = path / "comfyui_version.py"
            if version_file.is_file():
                entry["version_file"] = version_file.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()[:200]
            if result["detected_root"] is None:
                result["detected_root"] = str(path)
                result["version"] = entry.get("version_file")
        result["candidates"].append(entry)
    return result


def _bounded_find(roots: list[str], patterns: tuple[str, ...], max_files: int = 200) -> list[str]:
    hits: list[str] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for pattern in patterns:
            for match in glob.iglob(os.path.join(root, "**", pattern), recursive=True):
                if os.path.isfile(match):
                    hits.append(match)
                    if len(hits) >= max_files:
                        return sorted(hits)
    return sorted(hits)


def collect_maxine() -> dict:
    roots: list[str] = []
    env_roots = {}
    for name in MAXINE_ENV_VARS:
        value = os.environ.get(name)
        env_roots[name] = value
        if value and os.path.isdir(value):
            roots.append(value)
    for candidate in MAXINE_CANDIDATE_ROOTS:
        if os.path.isdir(candidate):
            roots.append(candidate)

    dlls = _bounded_find(roots, MAXINE_DLL_PATTERNS)
    models = _bounded_find(roots, MAXINE_MODEL_PATTERNS, max_files=60)

    ngc_hint = None
    for candidate in (
        os.path.join(os.environ.get("USERPROFILE", ""), ".ngc", "config"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "NVIDIA", "NGX"),
    ):
        if candidate and os.path.exists(candidate):
            ngc_hint = candidate

    return {
        "env_vars": env_roots,
        "roots_found": roots,
        "dlls": dlls,
        "models": models,
        "dll_count": len(dlls),
        "installed": bool(dlls),
        "ngc_hint": ngc_hint,
    }


def collect_toolchain() -> dict:
    result: dict = {}
    cmake = shutil.which("cmake")
    result["cmake"] = _run([cmake, "--version"])["stdout"].splitlines()[0] if cmake else None
    result["cmake_path"] = cmake

    ninja = shutil.which("ninja")
    result["ninja"] = ninja

    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if os.path.isfile(vswhere):
        found = _run(
            [
                vswhere,
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ]
        )
        result["visual_studio"] = found.get("stdout") or None
    else:
        result["visual_studio"] = None

    cl = shutil.which("cl")
    result["cl_on_path"] = cl
    if cl:
        result["cl_version"] = _run([cl])["stdout"].splitlines()[0] if True else None

    cuda = os.environ.get("CUDA_PATH")
    result["cuda_path"] = cuda
    if cuda and os.path.isdir(cuda):
        nvcc = os.path.join(cuda, "bin", "nvcc.exe")
        if os.path.isfile(nvcc):
            out = _run([nvcc, "--version"])
            result["nvcc"] = out.get("stdout", "")
    return result


def collect_disk(paths: list[str]) -> list[dict]:
    entries = []
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
            entries.append(
                {
                    "path": path,
                    "total_bytes": usage.total,
                    "free_bytes": usage.free,
                }
            )
        except OSError:
            continue
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", default=None, help="Explicit ComfyUI root")
    parser.add_argument("--json", default=None, help="Write the report to this path")
    parser.add_argument("--quiet", action="store_true", help="Do not print the report")
    args = parser.parse_args(argv)

    comfy = collect_comfyui(args.comfy_root)
    roots = [c["root"] for c in comfy["candidates"] if c["has_main_py"]]
    report = {
        "report_version": REPORT_VERSION,
        "generated_by": Path(__file__).name,
        "system": collect_system(),
        "python": collect_python(),
        "nvidia_smi": collect_nvidia_smi(),
        "comfyui": comfy,
        "maxine": collect_maxine(),
        "toolchain": collect_toolchain(),
        "disk": collect_disk(roots or [os.getcwd()]),
    }

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    if not args.quiet:
        print(text)

    blockers = []
    if not report["maxine"]["installed"]:
        blockers.append("Maxine VFX SDK not found locally")
    if not report["toolchain"].get("cmake_path"):
        blockers.append("CMake not found on PATH")
    if not report["toolchain"].get("visual_studio"):
        blockers.append("Visual Studio C++ x64 toolchain not detected")
    if not report["comfyui"]["detected_root"]:
        blockers.append("ComfyUI root not detected")
    if blockers:
        print("\nBLOCKERS:", file=sys.stderr)
        for item in blockers:
            print(f"  - {item}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
