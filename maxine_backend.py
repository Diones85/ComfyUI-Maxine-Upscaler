"""Runtime bindings for the NVIDIA Maxine VFX SDK.

The SDK is loaded lazily and only when a node runs. Importing this module never
touches a DLL and never reserves GPU memory, so ComfyUI still starts on a
machine without the SDK installed.

The DLLs are opened at runtime and every symbol is resolved by name, mirroring
NVIDIA's own ``NVVideoEffectsProxy.cpp``. Therefore this extension has no build
step and does not need an import library or a C++ compiler.

API references (verified against the public headers and samples):
- ``NvCVImage`` layout: nvvfx/include/nvCVImage.h
- effect and parameter selector strings: nvvfx/include/nvVideoEffects.h
- call order: apps/UpscalePipelineApp/UpscalePipeline.cpp
- DLL names and search path: nvvfx/src/NVVideoEffectsProxy.cpp
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

if __package__:  # ComfyUI loads custom nodes as packages.
    from .config import Config, find_sdk_root, load_config, resolve_layout, sdk_status
    from .memory_manager import ensure_capacity, estimate_session_bytes
else:  # Direct import from the repository root (tests, tools).
    from config import Config, find_sdk_root, load_config, resolve_layout, sdk_status  # type: ignore[no-redef]
    from memory_manager import ensure_capacity, estimate_session_bytes  # type: ignore[no-redef]

LOGGER = logging.getLogger("comfyui.maxine")

# Values from nvCVImage.h. RTX_CAMERA_IMAGE must stay 0, the header default.
NVCV_RGBA = 6
NVCV_BGR = 5
NVCV_U8 = 1
NVCV_F32 = 7
NVCV_CHUNKY = 0
NVCV_PLANAR = 1
NVCV_CPU = 0
NVCV_GPU = 1

# NVVFX_FX_SR_UPSCALE. Stable in every published header.
UPSCALE_EFFECT = "Upscale"

# Measured on the installed runtime 0.7.6.0 (reports/probe-runtime.json):
# "Upscale", "SuperRes" and "ArtifactReduction" are accepted, while
# "Video Super Res" returns "not yet implemented". The newer Video Super Res
# filter needs the VFX SDK 1.x line and is therefore not used here.
EFFECT_SELECTORS = {
    "Upscale": "Upscale",
    "super_res": "SuperRes",
    "artifact_reduction": "ArtifactReduction",
}

# SuperRes and ArtifactReduction take BGR planar float32 buffers (documented in
# the VFX SDK programming guide, sections "Super Resolution Filter" and
# "Artifact Reduction Filter"). Conversion from/to RGBA8 is done on the GPU by
# NvCVImage_Transfer, which supports chunky<->planar and u8<->f32 with a scale.
BGR_PLANAR_F32_SELECTORS = frozenset({"SuperRes", "ArtifactReduction"})

# NVVFX_MODE. SuperRes/ArtifactReduction document modes 0 and 1 only.
SUPER_RES_MODE_PARAMS = ("Mode",)
# Kept for compatibility with older header versions. Runtime 0.7.6 accepts Mode.
NVVFX_QUALITY_LEVEL = "QualityLevel"

NVVFX_INPUT_IMAGE_0 = "SrcImage0"
NVVFX_OUTPUT_IMAGE_0 = "DstImage0"
NVVFX_MODEL_DIRECTORY = "ModelDir"
NVVFX_STRENGTH = "Strength"
NVVFX_CUDA_STREAM = "CudaStream"
NVVFX_GPU = "GPU"

NVCV_SUCCESS = 0


class MaxineError(RuntimeError):
    """Base class for actionable Maxine failures."""


class MaxineSdkMissing(MaxineError):
    """The SDK (or one of its dependencies) could not be loaded."""


class MaxineCallError(MaxineError):
    """The SDK returned a non-zero NvCV_Status."""


class NvCVImage(ctypes.Structure):
    """ctypes mirror of ``struct NvCVImage`` from nvCVImage.h."""

    _fields_ = [
        ("width", ctypes.c_uint),
        ("height", ctypes.c_uint),
        ("pitch", ctypes.c_int),
        ("pixelFormat", ctypes.c_int),
        ("componentType", ctypes.c_int),
        ("pixelBytes", ctypes.c_ubyte),
        ("componentBytes", ctypes.c_ubyte),
        ("numComponents", ctypes.c_ubyte),
        ("planar", ctypes.c_ubyte),
        ("gpuMem", ctypes.c_ubyte),
        ("colorspace", ctypes.c_ubyte),
        ("reserved", ctypes.c_ubyte * 2),
        ("pixels", ctypes.c_void_p),
        ("deletePtr", ctypes.c_void_p),
        ("deleteProc", ctypes.c_void_p),
        ("bufferBytes", ctypes.c_ulonglong),
    ]


@dataclass
class _Libs:
    image: Any
    fx: Any
    image_alloc: Any
    image_dealloc: Any
    image_transfer: Any
    error_string: Any
    create_effect: Any
    destroy_effect: Any
    set_u32: Any
    set_f32: Any
    set_string: Any
    set_image: Any
    set_cuda_stream: Any
    load: Any
    run: Any
    get_version: Any
    version: str
    model_dir: Path | None = None


def _error_text(libs: _Libs | None, code: int) -> str:
    if libs is not None:
        try:
            raw = libs.error_string(code)
            if raw:
                return raw.decode("utf-8", "replace")
        except Exception:
            pass
    return f"NvCV_Status {code}"


def _status_error(libs: _Libs, code: int, context: str) -> MaxineCallError:
    return MaxineCallError(f"{context} failed: {_error_text(libs, code)} (code {code})")


def _find_dll(name: str, directories: list[Path]) -> Path | None:
    for directory in directories:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


# os.add_dll_directory returns a handle that must outlive the loaded DLL.
_DLL_DIR_HANDLES: list[Any] = []


class _Session:
    """One effect instance plus its fixed-size buffers."""

    def __init__(
        self,
        libs: _Libs,
        effect: str,
        width_in: int,
        height_in: int,
        width_out: int,
        height_out: int,
        *,
        strength: float | None,
        mode: int | None,
        model_dir: Path | None,
        gpu_device: int,
        scale: float | None,
    ) -> None:
        self.libs = libs
        self.effect = effect
        self.width_in = width_in
        self.height_in = height_in
        self.width_out = width_out
        self.height_out = height_out
        self.handle: ctypes.c_void_p | None = None
        self.src_cpu = NvCVImage()
        self.src_gpu = NvCVImage()
        self.dst_gpu = NvCVImage()
        self.dst_cpu = NvCVImage()
        self.tmp_gpu = NvCVImage()
        self._allocated: list[tuple[NvCVImage, int]] = []
        self._closed = False

        self.handle, self.selector = self._create_effect(effect)
        self.legacy_bgr = self.selector in BGR_PLANAR_F32_SELECTORS
        self.src_fx = self.src_gpu
        self.dst_fx = self.dst_gpu
        try:
            self._configure(
                strength=strength,
                mode=mode,
                model_dir=model_dir,
                gpu_device=gpu_device,
                scale=scale,
            )
            self._allocate()
            self._bind()
            code = libs.load(self.handle)
            if code != NVCV_SUCCESS:
                raise _status_error(libs, code, f"Loading the {effect} model")
        except Exception:
            self.close()
            raise

    # -- construction ---------------------------------------------------
    def _create_effect(self, effect: str) -> tuple[ctypes.c_void_p, str]:
        libs = self.libs
        candidates = (EFFECT_SELECTORS.get(effect, effect),)
        last_code = NVCV_SUCCESS
        for selector in candidates:
            handle = ctypes.c_void_p()
            code = libs.create_effect(selector.encode("ascii"), ctypes.byref(handle))
            if code == NVCV_SUCCESS and handle.value:
                LOGGER.info("Maxine effect %r created", selector)
                return handle, selector
            last_code = code
            LOGGER.debug(
                "Maxine effect %r unavailable: %s",
                selector,
                _error_text(libs, code),
            )
        tried = ", ".join(repr(name) for name in candidates)
        raise MaxineCallError(
            f"Could not create the Maxine effect ({tried}). "
            f"Last error: {_error_text(libs, last_code)} (code {last_code}). "
            "Install the matching Maxine VFX feature with install_feature.ps1."
        )

    def _configure(
        self,
        *,
        strength: float | None,
        mode: int | None,
        model_dir: Path | None,
        gpu_device: int,
        scale: float | None,
    ) -> None:
        libs = self.libs
        handle = self.handle

        # Only the TRT filters accept ModelDir. "Upscale" answers -5
        # (invalid selector for this effect) on runtime 0.7.6, so do not send it.
        if model_dir is not None and self.selector in BGR_PLANAR_F32_SELECTORS:
            code = libs.set_string(
                handle,
                NVVFX_MODEL_DIRECTORY.encode("ascii"),
                str(model_dir).encode("utf-8"),
            )
            if code != NVCV_SUCCESS:
                raise _status_error(libs, code, "Setting NVVFX_MODEL_DIRECTORY")

        if scale is not None:
            code = libs.set_f32(handle, b"Scale", ctypes.c_float(scale))
            if code != NVCV_SUCCESS:
                # The Upscale sample does not set Scale; it derives the factor
                # from the image sizes. Treat an unsupported Scale as benign.
                LOGGER.debug("NVVFX_SCALE not accepted: %s", _error_text(libs, code))

        if strength is not None:
            code = libs.set_f32(handle, NVVFX_STRENGTH.encode("ascii"), ctypes.c_float(strength))
            if code != NVCV_SUCCESS:
                raise _status_error(libs, code, "Setting NVVFX_STRENGTH")

        if mode is not None:
            last_code = NVCV_SUCCESS
            for param in SUPER_RES_MODE_PARAMS:
                code = libs.set_u32(handle, param.encode("ascii"), ctypes.c_uint(mode))
                if code == NVCV_SUCCESS:
                    LOGGER.info("Maxine quality mode %s=%d", param, mode)
                    break
                last_code = code
            else:
                raise _status_error(
                    libs,
                    last_code,
                    "Setting NVVFX_MODE",
                )

        if gpu_device:
            code = libs.set_u32(handle, NVVFX_GPU.encode("ascii"), ctypes.c_uint(gpu_device))
            if code != NVCV_SUCCESS:
                LOGGER.warning("NVVFX_GPU not accepted: %s", _error_text(libs, code))

    def _new_image(
        self,
        width: int,
        height: int,
        mem_space: int,
        *,
        pixel_format: int = NVCV_RGBA,
        component_type: int = NVCV_U8,
        layout: int = NVCV_CHUNKY,
    ) -> NvCVImage:
        image = NvCVImage()
        alignment = 32 if mem_space == NVCV_GPU else 1
        code = self.libs.image_alloc(
            ctypes.byref(image),
            width,
            height,
            pixel_format,
            component_type,
            layout,
            mem_space,
            alignment,
        )
        if code != NVCV_SUCCESS:
            raise _status_error(
                self.libs,
                code,
                f"Allocating a {width}x{height} buffer "
                f"(format {pixel_format}, type {component_type}, layout {layout}, "
                f"{'GPU' if mem_space == NVCV_GPU else 'CPU'})",
            )
        self._allocated.append((image, mem_space))
        return image

    def _allocate(self) -> None:
        # RGBA8 staging buffers are always used at the ComfyUI boundary.
        self.src_cpu = self._new_image(self.width_in, self.height_in, NVCV_CPU)
        self.src_gpu = self._new_image(self.width_in, self.height_in, NVCV_GPU)
        self.dst_gpu = self._new_image(self.width_out, self.height_out, NVCV_GPU)
        self.dst_cpu = self._new_image(self.width_out, self.height_out, NVCV_CPU)
        if self.legacy_bgr:
            self.src_fx = self._new_image(
                self.width_in,
                self.height_in,
                NVCV_GPU,
                pixel_format=NVCV_BGR,
                component_type=NVCV_F32,
                layout=NVCV_PLANAR,
            )
            self.dst_fx = self._new_image(
                self.width_out,
                self.height_out,
                NVCV_GPU,
                pixel_format=NVCV_BGR,
                component_type=NVCV_F32,
                layout=NVCV_PLANAR,
            )
        else:
            self.src_fx = self.src_gpu
            self.dst_fx = self.dst_gpu
        scratch_w = max(self.width_in, self.width_out)
        scratch_h = max(self.height_in, self.height_out)
        self.tmp_gpu = self._new_image(scratch_w, scratch_h, NVCV_GPU)

    def _bind(self) -> None:
        libs = self.libs
        for image, name in (
            (self.src_fx, NVVFX_INPUT_IMAGE_0),
            (self.dst_fx, NVVFX_OUTPUT_IMAGE_0),
        ):
            code = libs.set_image(self.handle, name.encode("ascii"), ctypes.byref(image))
            if code != NVCV_SUCCESS:
                raise _status_error(libs, code, f"Binding {name}")
        code = libs.set_cuda_stream(self.handle, NVVFX_CUDA_STREAM.encode("ascii"), None)
        if code != NVCV_SUCCESS:
            raise _status_error(libs, code, "Binding the CUDA stream")

    # -- execution ------------------------------------------------------
    def process(self, rgba: np.ndarray) -> np.ndarray:
        if self._closed or self.handle is None:
            raise MaxineError("Maxine session is closed")
        if rgba.shape != (self.height_in, self.width_in, 4):
            raise ValueError(
                f"session expects {self.width_in}x{self.height_in} RGBA, "
                f"got {rgba.shape[1]}x{rgba.shape[0]}"
            )

        libs = self.libs
        _copy_rows_into(self.src_cpu, rgba)

        code = libs.image_transfer(
            ctypes.byref(self.src_cpu),
            ctypes.byref(self.src_gpu),
            ctypes.c_float(1.0),
            None,
            ctypes.byref(self.tmp_gpu),
        )
        if code != NVCV_SUCCESS:
            raise _status_error(libs, code, "Uploading the image to the GPU")

        if self.legacy_bgr:
            # RGBA8 -> BGR planar float32, normalised to [0, 1] on the GPU.
            code = libs.image_transfer(
                ctypes.byref(self.src_gpu),
                ctypes.byref(self.src_fx),
                ctypes.c_float(1.0 / 255.0),
                None,
                ctypes.byref(self.tmp_gpu),
            )
            if code != NVCV_SUCCESS:
                raise _status_error(libs, code, "Converting RGBA8 to BGR planar float32")

        code = libs.run(self.handle, 0)
        if code != NVCV_SUCCESS:
            raise _status_error(libs, code, f"Running the {self.selector} effect")

        if self.legacy_bgr:
            # BGR planar float32 -> RGBA8, back to [0, 255].
            code = libs.image_transfer(
                ctypes.byref(self.dst_fx),
                ctypes.byref(self.dst_gpu),
                ctypes.c_float(255.0),
                None,
                ctypes.byref(self.tmp_gpu),
            )
            if code != NVCV_SUCCESS:
                raise _status_error(libs, code, "Converting BGR planar float32 to RGBA8")

        code = libs.image_transfer(
            ctypes.byref(self.dst_gpu),
            ctypes.byref(self.dst_cpu),
            ctypes.c_float(1.0),
            None,
            ctypes.byref(self.tmp_gpu),
        )
        if code != NVCV_SUCCESS:
            raise _status_error(libs, code, "Downloading the image from the GPU")

        result = _read_rows(self.dst_cpu)
        if self.legacy_bgr:
            # nvCVImage.h: most RGBA destinations leave alpha untouched, so the
            # staging buffer would return uninitialised alpha. Output is opaque.
            result[..., 3] = 255
        return result

    # -- teardown -------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        libs = self.libs
        if self.handle is not None:
            try:
                libs.destroy_effect(self.handle)
            except Exception:
                LOGGER.debug("NvVFX_DestroyEffect failed", exc_info=True)
            self.handle = None
        for image, _mem_space in reversed(self._allocated):
            try:
                libs.image_dealloc(ctypes.byref(image))
            except Exception:
                LOGGER.debug("NvCVImage_Dealloc failed", exc_info=True)
        self._allocated.clear()


def _copy_rows_into(image: NvCVImage, rgba: np.ndarray) -> None:
    if not rgba.flags.c_contiguous:
        rgba = np.ascontiguousarray(rgba)
    height, width = rgba.shape[:2]
    if image.width != width or image.height != height:
        raise ValueError("NvCVImage dimensions do not match the numpy buffer")
    row_bytes = width * 4
    source = rgba.ctypes.data
    destination = image.pixels
    if not destination:
        raise MaxineError("NvCVImage has no pixel buffer")
    pitch = image.pitch
    if pitch == row_bytes:
        ctypes.memmove(destination, source, row_bytes * height)
        return
    for y in range(height):
        ctypes.memmove(destination + y * pitch, source + y * row_bytes, row_bytes)


def _read_rows(image: NvCVImage) -> np.ndarray:
    width = int(image.width)
    height = int(image.height)
    result = np.empty((height, width, 4), dtype=np.uint8)
    row_bytes = width * 4
    destination = result.ctypes.data
    source = image.pixels
    if not source:
        raise MaxineError("NvCVImage has no pixel buffer")
    pitch = image.pitch
    if pitch == row_bytes:
        ctypes.memmove(destination, source, row_bytes * height)
        return result
    for y in range(height):
        ctypes.memmove(destination + y * row_bytes, source + y * pitch, row_bytes)
    return result


def _load_libraries(config: Config, root: Path) -> _Libs:
    layout = resolve_layout(root, config)
    search_dirs: list[Path] = []
    for candidate in (layout.bin_dir, layout.root, *layout.feature_bins, layout.root / "lib"):
        if candidate and candidate.is_dir() and candidate not in search_dirs:
            search_dirs.append(candidate)

    image_dll = _find_dll("NVCVImage.dll", search_dirs)
    fx_dll = _find_dll("NVVideoEffects.dll", search_dirs)
    if image_dll is None or fx_dll is None:
        missing = "NVCVImage.dll" if image_dll is None else "NVVideoEffects.dll"
        raise MaxineSdkMissing(
            f"Maxine SDK found at {root}, but {missing} is missing. "
            "Reinstall the SDK runtime and the feature packs."
        )

    # Keep the handles alive for the lifetime of the process: removing a
    # directory invalidates DLL resolution for already loaded libraries.
    path_entries = [str(d) for d in search_dirs]
    for directory in search_dirs:
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(directory)))
        except (AttributeError, OSError):
            LOGGER.debug("add_dll_directory failed for %s", directory, exc_info=True)
    os.environ["PATH"] = os.pathsep.join(path_entries + [os.environ.get("PATH", "")])

    try:
        image = ctypes.CDLL(str(image_dll))
        fx = ctypes.CDLL(str(fx_dll))
    except OSError as exc:
        raise MaxineSdkMissing(
            f"Failed to load the Maxine runtime from {layout.bin_dir}: {exc}. "
            "Check that the NVIDIA driver, the SDK runtime and its CUDA "
            "dependencies are installed for this Python architecture (x64)."
        ) from exc

    try:
        libs = _Libs(
        image=image,
        fx=fx,
        image_alloc=image.NvCVImage_Alloc,
        image_dealloc=image.NvCVImage_Dealloc,
        image_transfer=image.NvCVImage_Transfer,
        error_string=image.NvCV_GetErrorStringFromCode,
        create_effect=fx.NvVFX_CreateEffect,
        destroy_effect=fx.NvVFX_DestroyEffect,
        set_u32=fx.NvVFX_SetU32,
        set_f32=fx.NvVFX_SetF32,
        set_string=fx.NvVFX_SetString,
        set_image=fx.NvVFX_SetImage,
        set_cuda_stream=fx.NvVFX_SetCudaStream,
        load=fx.NvVFX_Load,
        run=fx.NvVFX_Run,
        get_version=fx.NvVFX_GetVersion,
        version="unknown",
        )
    except AttributeError as exc:
        raise MaxineSdkMissing(
            "The installed Maxine runtime does not export the expected symbols "
            f"({exc}). Install a current VFX SDK Core plus the matching feature "
            "packs, and remove stale copies of the SDK DLLs from PATH."
        ) from exc

    libs.image_alloc.argtypes = [
        ctypes.POINTER(NvCVImage),
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    libs.image_alloc.restype = ctypes.c_int
    libs.image_dealloc.argtypes = [ctypes.POINTER(NvCVImage)]
    libs.image_dealloc.restype = None
    libs.image_transfer.argtypes = [
        ctypes.POINTER(NvCVImage),
        ctypes.POINTER(NvCVImage),
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.POINTER(NvCVImage),
    ]
    libs.image_transfer.restype = ctypes.c_int
    libs.error_string.argtypes = [ctypes.c_int]
    libs.error_string.restype = ctypes.c_char_p

    libs.create_effect.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    libs.create_effect.restype = ctypes.c_int
    libs.destroy_effect.argtypes = [ctypes.c_void_p]
    libs.destroy_effect.restype = None
    libs.set_u32.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
    libs.set_u32.restype = ctypes.c_int
    libs.set_f32.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
    libs.set_f32.restype = ctypes.c_int
    libs.set_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    libs.set_string.restype = ctypes.c_int
    libs.set_image.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(NvCVImage)]
    libs.set_image.restype = ctypes.c_int
    libs.set_cuda_stream.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    libs.set_cuda_stream.restype = ctypes.c_int
    libs.load.argtypes = [ctypes.c_void_p]
    libs.load.restype = ctypes.c_int
    libs.run.argtypes = [ctypes.c_void_p, ctypes.c_int]
    libs.run.restype = ctypes.c_int
    libs.get_version.argtypes = [ctypes.POINTER(ctypes.c_uint)]
    libs.get_version.restype = ctypes.c_int

    version = ctypes.c_uint(0)
    if libs.get_version(ctypes.byref(version)) == NVCV_SUCCESS:
        value = version.value
        libs.version = (
            f"{(value >> 24) & 0xFF}.{(value >> 16) & 0xFF}."
            f"{(value >> 8) & 0xFF}.{value & 0xFF}"
        )
    # The discovered model directory must reach every session: without ModelDir
    # the SDK falls back to "./models" and TRT filters fail with "file not found".
    libs.model_dir = layout.model_dir
    LOGGER.info(
        "Maxine VFX runtime %s loaded from %s (%d DLL search directories)",
        libs.version,
        layout.bin_dir,
        len(_DLL_DIR_HANDLES),
    )
    LOGGER.info("Maxine model directory: %s", layout.model_dir)
    return libs


class Backend:
    """Owns the loaded DLLs and a small LRU cache of effect sessions."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or load_config()
        self._lock = threading.RLock()
        self._libs: _Libs | None = None
        self._sdk_root: Path | None = None
        self._model_dir: Path | None = self.config.model_dir
        self._sessions: OrderedDict[tuple[Any, ...], _Session] = OrderedDict()
        self._closed = False

    def _ensure_libs(self) -> _Libs:
        if self._libs is not None:
            return self._libs
        root = find_sdk_root(self.config)
        if root is None:
            status = sdk_status(self.config)
            raise MaxineSdkMissing(
                "NVIDIA Maxine VFX SDK was not found. Install the public NVIDIA "
                "Video Effects runtime, or the VFX SDK Core with its features, "
                "then set MAXINE_SDK_ROOT or create config.json. "
                f"Details: {status.get('hint', 'no SDK root detected')}"
            )
        self._libs = _load_libraries(self.config, root)
        self._sdk_root = root
        self._model_dir = self.config.model_dir or self._libs.model_dir
        return self._libs

    def run(
        self,
        effect: str,
        rgba: np.ndarray,
        width_out: int,
        height_out: int,
        *,
        strength: float | None = None,
        mode: int | None = None,
        scale: float | None = None,
    ) -> np.ndarray:
        if self._closed:
            raise MaxineError("Maxine backend is closed")
        if not isinstance(rgba, np.ndarray) or rgba.dtype != np.uint8:
            raise ValueError("rgba must be a uint8 numpy array")
        if rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError("rgba must have shape [H, W, 4]")

        height_in, width_in = int(rgba.shape[0]), int(rgba.shape[1])
        with self._lock:
            libs = self._ensure_libs()
            key = (
                effect,
                width_in,
                height_in,
                width_out,
                height_out,
                None if strength is None else round(float(strength), 6),
                mode,
                self._model_dir,
            )
            session = self._sessions.get(key)
            if session is None:
                selector = EFFECT_SELECTORS.get(effect, effect)
                estimate = estimate_session_bytes(
                    width_in,
                    height_in,
                    width_out,
                    height_out,
                    planar_f32=selector in BGR_PLANAR_F32_SELECTORS,
                )
                ensure_capacity(estimate, self.config.gpu_device)
                LOGGER.info(
                    "Creating Maxine session %s %dx%d -> %dx%d (buffers: %s)",
                    effect,
                    width_in,
                    height_in,
                    width_out,
                    height_out,
                    estimate.describe(),
                )
                session = _Session(
                    libs,
                    effect,
                    width_in,
                    height_in,
                    width_out,
                    height_out,
                    strength=strength,
                    mode=mode,
                    model_dir=self._model_dir,
                    gpu_device=self.config.gpu_device,
                    scale=scale,
                )
                self._sessions[key] = session
                self._evict()
            else:
                self._sessions.move_to_end(key)
            return session.process(rgba)

    def _evict(self) -> None:
        limit = max(1, int(self.config.max_cached_sessions))
        while len(self._sessions) > limit:
            _key, session = self._sessions.popitem(last=False)
            LOGGER.info("Destroying cached Maxine session")
            session.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for session in self._sessions.values():
                session.close()
            self._sessions.clear()
            self._libs = None

    def status(self) -> dict[str, Any]:
        status = sdk_status(self.config)
        status.update(
            {
                "loaded": self._libs is not None,
                "version": self._libs.version if self._libs else None,
                "cached_sessions": len(self._sessions),
            }
        )
        return status


_default_backend: Backend | None = None
_default_lock = threading.Lock()


def get_backend(config: Config | None = None) -> Backend:
    global _default_backend
    with _default_lock:
        if _default_backend is None or _default_backend._closed:
            _default_backend = Backend(config)
        return _default_backend


def close_backend() -> None:
    global _default_backend
    with _default_lock:
        if _default_backend is not None:
            _default_backend.close()
            _default_backend = None


def backend_status(config: Config | None = None) -> dict[str, Any]:
    """Status report that never loads a DLL."""

    status = sdk_status(config)
    status.update(
        {
            "loaded": _default_backend is not None and not _default_backend._closed,
            "version": (
                _default_backend._libs.version
                if _default_backend is not None and _default_backend._libs is not None
                else None
            ),
        }
    )
    return status


atexit.register(close_backend)
