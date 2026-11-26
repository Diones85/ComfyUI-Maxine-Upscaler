"""ComfyUI nodes for the NVIDIA Maxine VFX filters.

All SDK work happens inside ``upscale``/``super_resolution``. Class attributes,
INPUT_TYPES and the module import are pure Python, so ComfyUI starts normally
when the SDK is missing.
"""

from __future__ import annotations

import logging

import torch

if __package__:
    from . import image_utils as iu
    from .maxine_backend import MaxineError, get_backend
else:  # Direct import from the repository root (tests, tools).
    import image_utils as iu  # type: ignore[no-redef]
    from maxine_backend import MaxineError, get_backend  # type: ignore[no-redef]

LOGGER = logging.getLogger("comfyui.maxine")

CATEGORY = "NVIDIA Maxine"

# SuperRes and ArtifactReduction document exactly two modes.
SUPER_RES_MODE_CHOICES = ("0", "1")

SUPER_RES_MODE_TOOLTIP = (
    "0: less enhancement, removes more encoding artifacts (low-quality video). "
    "1: more enhancement, suited to high-quality or lossless video."
)


def _run_batch(
    image: torch.Tensor,
    *,
    effect: str,
    scale_label: str,
    strength: float | None = None,
    mode: int | None = None,
) -> torch.Tensor:
    tensor = iu.validate_image(image)
    batch, height, width, _channels = tensor.shape
    if effect == "artifact_reduction":
        geometry = iu.same_size_geometry(width, height)
        iu.check_artifact_reduction_limits(geometry)
    else:
        geometry = iu.compute_geometry(width, height, scale_label)
    if effect == "super_res":
        iu.check_super_resolution_limits(geometry, mode or 0)

    output = torch.empty(
        (batch, geometry.height_out, geometry.width_out, 3),
        dtype=torch.float32,
    )
    if batch == 0:
        return output

    backend = get_backend()
    for index in range(batch):
        rgba = iu.to_rgba_u8(tensor[index])
        result = backend.run(
            effect,
            rgba,
            geometry.width_out,
            geometry.height_out,
            strength=strength,
            mode=mode,
        )
        iu.rgba_u8_to_tensor(result, output, index)
    return output


class MaxineFastUpscale:
    """Fast Maxine Upscale filter (NVVFX_FX_SR_UPSCALE)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": (list(iu.SCALE_LABELS), {"default": "2x"}),
                "strength": (
                    "FLOAT",
                    {
                        "default": 0.4,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sharpening strength. The SDK default is 0.4.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "NVIDIA Maxine VFX Upscale filter. Fast, light, adjustable sharpening. "
        "Requires the Maxine VFX SDK and the nvvfxupscale feature."
    )

    def upscale(self, image, scale, strength):
        try:
            result = _run_batch(
                image,
                effect="Upscale",
                scale_label=scale,
                strength=float(strength),
            )
        except MaxineError as exc:
            raise RuntimeError(f"Maxine Upscale failed: {exc}") from exc
        return (result,)


class MaxineSuperResolution:
    """Maxine SuperRes filter (NVVFX_FX_SUPER_RES), BGR planar float32."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": (list(iu.SCALE_LABELS), {"default": "2x"}),
                "mode": (
                    list(SUPER_RES_MODE_CHOICES),
                    {"default": "1", "tooltip": SUPER_RES_MODE_TOOLTIP},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "super_resolution"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "NVIDIA Maxine SuperRes filter: AI super resolution with two quality "
        "modes. The backend converts RGBA8 to the BGR planar float32 format "
        "this filter requires. Input must be at least 90x90. Validated on the "
        "Maxine VFX runtime 0.7.6."
    )

    def super_resolution(self, image, scale, mode):
        try:
            result = _run_batch(
                image,
                effect="super_res",
                scale_label=scale,
                mode=int(mode),
            )
        except MaxineError as exc:
            raise RuntimeError(f"Maxine Super Resolution failed: {exc}") from exc
        return (result,)


class MaxineArtifactReduction:
    """Maxine ArtifactReduction filter (NVVFX_FX_ARTIFACT_REDUCTION)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (
                    list(SUPER_RES_MODE_CHOICES),
                    {
                        "default": "0",
                        "tooltip": (
                            "0: lighter artifact removal, preserves gradients "
                            "(higher bitrate). 1: stronger removal (lower bitrate)."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "artifact_reduction"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "NVIDIA Maxine ArtifactReduction filter: removes H.264 blocking, "
        "ringing and mosquito noise without changing resolution. Input range "
        "90p to 1080p. Validated on the Maxine VFX runtime 0.7.6."
    )

    def artifact_reduction(self, image, mode):
        try:
            result = _run_batch(
                image,
                effect="artifact_reduction",
                scale_label="1x",
                mode=int(mode),
            )
        except MaxineError as exc:
            raise RuntimeError(f"Maxine Artifact Reduction failed: {exc}") from exc
        return (result,)


NODE_CLASS_MAPPINGS = {
    "MaxineFastUpscale": MaxineFastUpscale,
    "MaxineSuperResolution": MaxineSuperResolution,
    "MaxineArtifactReduction": MaxineArtifactReduction,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaxineFastUpscale": "Maxine Fast Upscale",
    "MaxineSuperResolution": "Maxine Super Resolution",
    "MaxineArtifactReduction": "Maxine Artifact Reduction",
}
