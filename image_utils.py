"""IMAGE tensor helpers, colour conversion and exact ratio geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

# Rational scale factors documented for the Upscale filter.
SCALE_RATIOS: dict[str, tuple[int, int]] = {
    "4/3x": (4, 3),
    "1.5x": (3, 2),
    "2x": (2, 1),
    "3x": (3, 1),
    "4x": (4, 1),
}

SCALE_LABELS = tuple(SCALE_RATIOS.keys())

# Conservative input limits from the legacy Super Resolution documentation.
# "2160p", "720p" and "540p" are interpreted on the larger image dimension.
VSR_MAX_INPUT_DIM_BY_SCALE: dict[str, int] = {
    "4/3x": 3840,
    "1.5x": 3840,
    "2x": 3840,
    "3x": 1280,
    "4x": 960,
}
VSR_MIN_INPUT_DIM = 90


class ImageValidationError(ValueError):
    """Raised when a tensor does not satisfy the ComfyUI IMAGE contract."""


@dataclass(frozen=True)
class Geometry:
    width_in: int
    height_in: int
    width_out: int
    height_out: int
    scale_label: str
    numerator: int
    denominator: int


def validate_image(image: Any) -> torch.Tensor:
    """Validate a ComfyUI IMAGE tensor and return it as float32 ``[B,H,W,3]``.

    The input is never modified in place.
    """

    if not isinstance(image, torch.Tensor):
        raise ImageValidationError(
            f"image must be a torch.Tensor, got {type(image).__name__}"
        )
    if image.dim() != 4:
        raise ImageValidationError(
            f"image must be [B,H,W,3], got shape {tuple(image.shape)}"
        )
    if image.shape[-1] != 3:
        raise ImageValidationError(
            f"image must have 3 RGB channels, got {image.shape[-1]}"
        )
    if image.shape[1] < 1 or image.shape[2] < 1:
        raise ImageValidationError(
            f"image has invalid spatial size {tuple(image.shape[1:3])}"
        )
    if image.dtype not in (torch.float32, torch.float16, torch.float64, torch.bfloat16):
        raise ImageValidationError(
            f"image dtype must be floating point, got {image.dtype}"
        )

    tensor = image
    if not tensor.is_floating_point():
        raise ImageValidationError("image must be floating point")
    if not torch.isfinite(tensor).all():
        raise ImageValidationError("image contains NaN or Inf values")

    if tensor.dtype is not torch.float32 or not tensor.is_contiguous():
        tensor = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    else:
        tensor = tensor.detach()
    return tensor


def parse_scale(label: str) -> tuple[int, int]:
    try:
        return SCALE_RATIOS[label]
    except KeyError as exc:
        allowed = ", ".join(SCALE_LABELS)
        raise ImageValidationError(
            f"unsupported scale {label!r}; expected one of: {allowed}"
        ) from exc


def compute_geometry(
    width: int,
    height: int,
    scale_label: str,
    *,
    strict: bool = True,
) -> Geometry:
    """Compute output size with exact rational ratios, never independent rounding."""

    numerator, denominator = parse_scale(scale_label)
    if (width * numerator) % denominator or (height * numerator) % denominator:
        if strict:
            raise ImageValidationError(
                f"{width}x{height} is not divisible by {denominator} for scale "
                f"{scale_label}. Use dimensions divisible by {denominator} or "
                "resize/crop before the node; pad_crop is not implemented."
            )
        raise ImageValidationError("non-strict geometry is not implemented")

    width_out = width * numerator // denominator
    height_out = height * numerator // denominator

    # The SDK requires width ratio to equal height ratio exactly.
    if width_out * denominator != numerator * width:
        raise ImageValidationError("internal geometry error: width ratio mismatch")
    if height_out * denominator != numerator * height:
        raise ImageValidationError("internal geometry error: height ratio mismatch")

    return Geometry(
        width_in=width,
        height_in=height,
        width_out=width_out,
        height_out=height_out,
        scale_label=scale_label,
        numerator=numerator,
        denominator=denominator,
    )


def check_super_resolution_limits(geometry: Geometry, mode: int) -> None:
    """Reject geometry outside the documented Super Resolution range."""

    longest = max(geometry.width_in, geometry.height_in)
    if longest < VSR_MIN_INPUT_DIM or min(geometry.width_in, geometry.height_in) < VSR_MIN_INPUT_DIM:
        raise ImageValidationError(
            f"Super Resolution requires at least {VSR_MIN_INPUT_DIM}x"
            f"{VSR_MIN_INPUT_DIM}; got {geometry.width_in}x{geometry.height_in}."
        )

    limit = VSR_MAX_INPUT_DIM_BY_SCALE[geometry.scale_label]
    if longest > limit:
        raise ImageValidationError(
            f"Super Resolution at {geometry.scale_label} accepts inputs up to "
            f"{limit}px on the longest side (documented 2160p/720p/540p ceilings). "
            f"Got {geometry.width_in}x{geometry.height_in}."
        )

    if mode in (8, 9, 10, 11, 12, 13, 14, 15) and (
        geometry.width_out != geometry.width_in
        or geometry.height_out != geometry.height_in
    ):
        raise ImageValidationError(
            "denoise and deblur modes require output size equal to input size"
        )


def same_size_geometry(width: int, height: int) -> Geometry:
    """Geometry for filters that never change resolution (ArtifactReduction)."""

    return Geometry(
        width_in=width,
        height_in=height,
        width_out=width,
        height_out=height,
        scale_label="1x",
        numerator=1,
        denominator=1,
    )


def check_artifact_reduction_limits(geometry: Geometry) -> None:
    """Documented ArtifactReduction range: 90p to 1080p, resolution preserved."""

    longest = max(geometry.width_in, geometry.height_in)
    if min(geometry.width_in, geometry.height_in) < VSR_MIN_INPUT_DIM:
        raise ImageValidationError(
            f"ArtifactReduction requires at least {VSR_MIN_INPUT_DIM}x"
            f"{VSR_MIN_INPUT_DIM}; got {geometry.width_in}x{geometry.height_in}."
        )
    if longest > 1920:
        raise ImageValidationError(
            "ArtifactReduction accepts inputs up to 1080p (1920px on the "
            f"longest side); got {geometry.width_in}x{geometry.height_in}. "
            "Split the image or downscale before this node."
        )


def estimate_bytes(batch: int, width: int, height: int, channels: int = 3) -> int:
    return int(batch) * int(width) * int(height) * int(channels) * 4


def to_rgba_u8(frame: torch.Tensor) -> "Any":
    """Convert one ``[H,W,3]`` float tensor in [0,1] to ``[H,W,4]`` uint8 RGBa.

    Quantisation is ``round(x * 255)`` after clamping. Alpha is opaque.
    """

    import numpy as np

    array = frame.detach().to(dtype=torch.float32, device="cpu").clamp(0.0, 1.0)
    array = torch.round(array * 255.0).to(dtype=torch.uint8).numpy()
    rgba = np.empty((array.shape[0], array.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = array
    rgba[..., 3] = 255
    return rgba


def rgba_u8_to_tensor(rgba: "Any", out: torch.Tensor, index: int) -> None:
    """Copy an ``[H,W,4]`` uint8 buffer into ``out[index]`` as float RGB."""

    import numpy as np

    if not isinstance(rgba, np.ndarray) or rgba.dtype != np.uint8:
        raise ImageValidationError("backend must return a uint8 numpy array")
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ImageValidationError(
            f"backend returned shape {rgba.shape}; expected [H,W,4]"
        )

    expected = tuple(out.shape[1:3])
    if rgba.shape[:2] != expected:
        raise ImageValidationError(
            f"backend returned {rgba.shape[1]}x{rgba.shape[0]}, expected "
            f"{expected[1]}x{expected[0]}"
        )

    rgb = torch.from_numpy(np.ascontiguousarray(rgba[..., :3]))
    out[index].copy_(rgb.to(dtype=torch.float32).div_(255.0))


def bgra_to_rgba_u8(buffer: "Any") -> "Any":
    """Swap B and R channels in place on an ``[H,W,4]`` uint8 buffer."""

    import numpy as np

    if not isinstance(buffer, np.ndarray) or buffer.ndim != 3 or buffer.shape[2] != 4:
        raise ImageValidationError("bgra_to_rgba_u8 expects [H,W,4] uint8")
    swizzled = np.ascontiguousarray(buffer[..., [2, 1, 0, 3]])
    return swizzled
