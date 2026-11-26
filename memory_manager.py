"""Memory estimates and guards for Maxine buffers.

Maxine allocates its own CUDA buffers through NvCVImage, outside the PyTorch
allocator. This module estimates those buffers and refuses obviously unsafe
allocations before the SDK fails with an opaque error.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

MB = 1024 * 1024


class InsufficientMemoryError(RuntimeError):
    """Raised when a Maxine session cannot be allocated safely."""


class _MEMORYSTATUSEX(ctypes.Structure):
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


def available_ram_bytes() -> int | None:
    """Return available physical RAM on Windows, or ``None`` if unknown."""

    try:
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullAvailPhys)
    except (AttributeError, OSError):
        return None


def available_vram_bytes(device_index: int = 0) -> int | None:
    """Return free VRAM reported by PyTorch, or ``None`` if CUDA is absent."""

    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, _total = torch.cuda.mem_get_info(device_index)
        return int(free)
    except Exception:
        return None


@dataclass(frozen=True)
class BufferEstimate:
    gpu_bytes: int
    cpu_bytes: int

    def describe(self) -> dict[str, int]:
        return {
            "gpu_mib": self.gpu_bytes // MB,
            "cpu_mib": self.cpu_bytes // MB,
        }


def estimate_session_bytes(
    width_in: int,
    height_in: int,
    width_out: int,
    height_out: int,
    *,
    planar_f32: bool = False,
) -> BufferEstimate:
    """Estimate input, output and transfer scratch buffers.

    Each RGBA8 image costs 4 bytes per pixel. Maxine needs one input image, one
    output image and one scratch buffer sized like the largest of the two.
    SuperRes/ArtifactReduction additionally keep BGR planar float32 input and
    output buffers on the GPU, at 12 bytes per pixel each.
    """

    src = 4 * width_in * height_in
    dst = 4 * width_out * height_out
    scratch = max(src, dst)
    fx = 3 * (src + dst) if planar_f32 else 0
    # GPU: input, output, scratch, optional float32 effect buffers.
    # CPU: input staging plus output staging.
    return BufferEstimate(gpu_bytes=src + dst + scratch + fx, cpu_bytes=src + dst)


def ensure_capacity(
    estimate: BufferEstimate,
    device_index: int = 0,
    *,
    gpu_headroom_bytes: int = 768 * MB,
    ram_headroom_bytes: int = 512 * MB,
    safety_factor: float = 1.15,
) -> None:
    """Raise ``InsufficientMemoryError`` when the session would not fit."""

    required_gpu = int(estimate.gpu_bytes * safety_factor) + gpu_headroom_bytes
    free_gpu = available_vram_bytes(device_index)
    if free_gpu is not None and free_gpu < required_gpu:
        raise InsufficientMemoryError(
            "Not enough free VRAM for the Maxine session: "
            f"needs about {required_gpu // MB} MiB (buffers plus headroom), "
            f"only {free_gpu // MB} MiB free on GPU {device_index}. "
            "Close other GPU workloads, reduce the image size or batch size, "
            "or run the node on a smaller image."
        )

    required_ram = int(estimate.cpu_bytes * safety_factor) + ram_headroom_bytes
    free_ram = available_ram_bytes()
    if free_ram is not None and free_ram < required_ram:
        raise InsufficientMemoryError(
            "Not enough free system RAM to stage the Maxine buffers: "
            f"needs about {required_ram // MB} MiB, only {free_ram // MB} MiB "
            "available."
        )
