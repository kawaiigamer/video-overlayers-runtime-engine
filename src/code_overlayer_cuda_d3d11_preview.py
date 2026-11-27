"""4K video overlay pipeline with CUDA compositor and GPU-resident NVDEC input.

Pipeline stages:
  1. PyNvVideoCodec/NVDEC keeps file-decoded NV12 frames in GPU memory.
  2. Sparse NV12 alpha compositing runs on CUDA; overlay tables are cached on-device.
  3. Native CUDA<->D3D11 interop presents NV12 without a host readback.
  4. CPU remains responsible for orchestration, file I/O, Pygments/PIL text rasterization,
     window events, and optional host-camera/FFmpeg compatibility paths.

For the GPU-resident file path use --decode_backend pynvvideocodec. The legacy
ffmpeg_host and OpenCV camera paths necessarily cross system memory.
"""
import io
import os
import sys
import time
import random
import subprocess
import argparse
import queue
import threading
from typing import Optional, Tuple, Generator, List, Dict, Iterator, Union, Literal
from dataclasses import dataclass
from pathlib import Path
from debug_utils import run_test_seq

import cv2
import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
from cv2_enumerate_cameras import enumerate_cameras
from numba import njit, prange, get_num_threads, set_num_threads, cuda
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import get_lexer_by_name
from pygments.styles import get_style_by_name
from PIL import Image, ImageDraw

NUMBA_MAX_THREADS = 8  # Raise after measuring CPU scaling on the target machine.

@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class Area:
    height: int
    width: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class CameraInfo:
    index: int
    backend: int
    name: str
    vid: int
    pid: int
    resolution: Area

    def __str__(self) -> str:
        return f"Index: {self.index}, Backend: {self.backend}, Name:  {self.name}, VID: {self.vid}, PID: {self.pid}, Resolution: {self.resolution}"


@dataclass(frozen=True)
class OverlayParams:
    size: Area
    bgra: np.ndarray

    # Sparse luma data. All arrays follow the same row-major active-pixel order.
    active_x: np.ndarray          # int32
    active_y: np.ndarray          # int32
    active_alpha: np.ndarray      # uint8
    active_y_premul: np.ndarray   # float32: Y * alpha

    # Four parity-specific UV block lists, concatenated into one array.
    # For each block, the alpha sum and premultiplied Cb/Cr sums are precomputed.
    active_blocks: np.ndarray        # int32, (total_blocks, 2): local (bx, by)
    active_block_offsets: np.ndarray  # int32, (5,)
    active_uv_alpha: np.ndarray       # uint16, sum(alpha) for the 2x2 block
    active_uv_cb_premul: np.ndarray   # float64, sum(Cb * alpha)
    active_uv_cr_premul: np.ndarray   # float64, sum(Cr * alpha)

    def byte_size(self) -> int:
        arrays = (
            self.bgra, self.active_x, self.active_y, self.active_alpha,
            self.active_y_premul, self.active_blocks, self.active_block_offsets,
            self.active_uv_alpha, self.active_uv_cb_premul, self.active_uv_cr_premul,
        )
        return sum(array.nbytes for array in arrays)


@dataclass
class VideoEngineOverlayer:
    params: OverlayParams
    moving_gen: Iterator[Tuple[int, int]]


class TimeMetrics:

    @staticmethod
    def new() -> float:
        return time.perf_counter()

    @staticmethod
    def elapsed_beetween(first: float, second: float, round_to: int = 5) -> float:
        return round(second - first, round_to)

    @staticmethod
    def elapsed_from(first: float, round_to: int = 5) -> float:
        return TimeMetrics.elapsed_beetween(first, time.perf_counter(), round_to)


class TimeMetricsColorizer:
    _TERMINAL_RESET: str = "[0m"
    _ANSI_SEQUENCE_ESC = "\x1b"
    _RED = "[1;31;49m"
    _MAGENTA = "[1;95;49m"
    _PUR_AND_MAG = "[1;38;5;93m"
    _BLUE = "[1;94;49m"
    _CYAN = "[1;96;49m"
    _GREEN = "[1;92m"

    @classmethod
    def _format(cls, value: float, colour: str) -> str:
        return f"{cls._ANSI_SEQUENCE_ESC}{colour}{value}{cls._ANSI_SEQUENCE_ESC}{cls._TERMINAL_RESET}"

    @classmethod
    def colorize_full_frame(cls, value: float) -> str:
        if value > 0.8:
            colour = cls._RED
        elif value > 0.060:
            colour = cls._MAGENTA
        elif value > 0.040:
            colour = cls._PUR_AND_MAG
        elif value > 0.022:
            colour = cls._BLUE
        elif value > 0.016:
            colour = cls._CYAN
        else:
            colour = cls._GREEN
        return cls._format(value, colour)

    @classmethod
    def colorize_overlayer(cls, value: float) -> str:
        if value > 0.02:
            colour = cls._RED
        elif value > 0.015:
            colour = cls._MAGENTA
        elif value > 0.0125:
            colour = cls._BLUE
        elif value > 0.01:
            colour = cls._PUR_AND_MAG
        else:
            colour = cls._GREEN
        return cls._format(value, colour)

    @classmethod
    def colorize_fps(cls, value: float) -> str:
        if value > 120:
            colour = cls._GREEN
        elif value > 60:
            colour = cls._PUR_AND_MAG
        elif value > 30:
            colour = cls._MAGENTA
        else:
            colour = cls._RED
        return cls._format(value, colour)


class Convertors:

    @staticmethod
    def randfloat(lim: Tuple[float, float], round_to: int = 2) -> float:
        return round(random.uniform(lim[0], lim[1]), round_to)

    @staticmethod
    def randint(lim: Tuple[int, int]) -> int:
        return random.randint(lim[0], lim[1])

    @staticmethod
    def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
        return "#{:02x}{:02x}{:02x}".format(*rgb)

    @staticmethod
    def bytes_to_mb(bytes_count: int, round_to: int = 3) -> float:
        return round(bytes_count / (1024 ** 2), round_to)

    @staticmethod
    def path_to_dir_fiile(path: str) -> str:
        return str(Path(__file__).resolve().parent / path)

    @staticmethod
    def path_to_root(path: str) -> str:
        return str(Path(__file__).resolve().parent.parent / path)

    @staticmethod
    def current_script_dir() -> Path:
        return Path(__file__).resolve().parent

    @staticmethod
    def root_dir() -> Path:
        return Path(__file__).resolve().parent.parent


class TransparentImageFormatter(ImageFormatter):

    def __init__(self, *args, transparent_background=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.transparent_background = transparent_background

    def format(self, tokensource: Generator, outfile: io.BytesIO) -> None:
        self._create_drawables(tokensource)
        self._draw_line_numbers()
        background = (0, 0, 0, 0) if self.transparent_background else self.background_color
        image = Image.new("RGBA", self._get_image_size(self.maxlinelength, self.maxlineno), background)
        self._paint_line_number_bg(image)
        draw = ImageDraw.Draw(image)
        for pos, value, font, text_fg, text_bg in self.drawables:
            if text_bg:
                text_size = font.getbbox(value)[2:]
                draw.rectangle([pos[0], pos[1], pos[0] + text_size[0], pos[1] + text_size[1]], fill=text_bg)
            draw.text(pos, value, font=font, fill=text_fg)
        image.save(outfile, self.image_format.upper())

class OverlayersStorage:
    _FONT_LIMS: Dict[str, Tuple[int, int]] = {"640x480": (12, 18), "HD": (14, 20), "FHD": (16, 23), "2K": (54, 68), "4K": (138, 156), }
    _STYLES_PRESETS: Tuple[str] = ["default", "dracula", "emacs", "fruity", "vim", "lightbulb", "material", "monokai", "night-owl", "one-dark", "solarized-dark"]

    def __init__(self, base_code_dir: str, storage_length: int = 24, langs: Tuple[str] = ("C", "python", "csharp")):
        self._langs = langs
        self._length = storage_length
        self._chunks: List[Tuple[str, str]] = []
        self._overlays_params: List[OverlayParams] = []
        self._base_code_dir_path: str = Convertors.path_to_root(base_code_dir)

    def __len__(self) -> int:
        return len(self._overlays_params)

    def max_storage_length(self) -> int:
        return self._length

    def chunks_symbols_count(self) -> int:
        return sum([len(ct[1]) for ct in self._chunks])

    def overlayers_params_byte_size(self) -> int:
        return sum([op.byte_size() for op in self._overlays_params])

    @classmethod
    def _get_random_code_chunk(cls, filepath: str, chunk_size: int = 42) -> str:
        file_size = os.path.getsize(filepath)
        if file_size == 0:
            return ""
        with open(filepath, 'rb') as f:
            random_offset = random.randint(0, max(0, file_size - 1))
            f.seek(random_offset)
            if random_offset > 0:
                f.readline()
            lines = [f.readline() for _ in range(chunk_size)]
            lines = [line for line in lines if line]
            if len(lines) < chunk_size and random_offset > 0:
                f.seek(0)
                lines = [f.readline() for _ in range(chunk_size)]
                lines = [line for line in lines if line]
        return b"".join(lines).decode('utf-8', errors='replace')

    @classmethod
    def _resize_rgba(cls, image: np.ndarray, scale: float) -> np.ndarray:
        rgba = image.astype(np.float32) / 255.0
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3:4]
        rgb *= alpha
        h, w = image.shape[:2]
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(alpha, new_size, interpolation=cv2.INTER_LINEAR)
        if alpha.ndim == 2:
            alpha = alpha[:, :, None]
        rgb = np.divide(rgb, alpha, out=np.zeros_like(rgb), where=alpha > 1e-6)
        result = np.concatenate((rgb, alpha), axis=2)
        return np.clip(result * 255.0, 0, 255).astype(np.uint8)

    def _highlighted_code_image(self, code: str, lang: str, style: str, font_size: int, background_rgb: Optional[Tuple[int, int, int]] = None, transparent: bool = True) -> np.ndarray:
        default_style = get_style_by_name(style)
        class ExtendedStyle(default_style):
            styles = {token: f"bold {rule}".replace("nobold", "").strip() for token, rule in default_style.styles.items()}
            background_color = default_style.background_color if background_rgb is None else Convertors.rgb_to_hex(background_rgb)

        formatter = TransparentImageFormatter(style=ExtendedStyle, font_size=font_size, line_numbers=False, line_pad=4, image_pad=0, transparent_background=transparent)
        highlighted = highlight(code, get_lexer_by_name(lang), formatter)
        with Image.open(io.BytesIO(highlighted)) as source:
            rgba = np.array(source.convert("RGBA"))
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)

    def _prepare_overlay_params(self, highlighted_code_image: np.ndarray, scale: float = 1.0) -> OverlayParams:
        overlay = highlighted_code_image
        if scale != 1.0:
            overlay = self._resize_rgba(overlay, scale)

        height, width = overlay.shape[:2]
        alpha_plane = overlay[:, :, 3]
        ys, xs = np.nonzero(alpha_plane)
        xs = np.ascontiguousarray(xs, dtype=np.int32)
        ys = np.ascontiguousarray(ys, dtype=np.int32)

        if xs.size == 0:
            active_alpha = np.empty(0, dtype=np.uint8)
            active_y_premul = np.empty(0, dtype=np.float32)
            active_blocks = np.empty((0, 2), dtype=np.int32)
            active_block_offsets = np.zeros(5, dtype=np.int32)
            active_uv_alpha = np.empty(0, dtype=np.uint16)
            active_uv_cb_premul = np.empty(0, dtype=np.float64)
            active_uv_cr_premul = np.empty(0, dtype=np.float64)
        else:
            # Convert only non-transparent pixels. Keeping sparse precomputed data
            # is substantially smaller than a full HxWx3 float32 YCbCr image.
            active_alpha = np.ascontiguousarray(alpha_plane[ys, xs], dtype=np.uint8)
            pixels = overlay[ys, xs, :3].astype(np.float32, copy=False)
            b = pixels[:, 0]
            g = pixels[:, 1]
            r = pixels[:, 2]

            y_values = 0.114 * b + 0.587 * g + 0.299 * r
            cb_values = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
            cr_values = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
            alpha_f32 = active_alpha.astype(np.float32)
            active_y_premul = np.ascontiguousarray(y_values * alpha_f32, dtype=np.float32)

            # For a given overlay origin parity, one UV sample covers a different
            # pair of local columns/rows. Build four compact block maps once.
            # Flattened keys are sorted in row-major order, improving cache locality
            # in the per-frame kernel. width + 1 is larger than every local block x.
            block_stride = width + 1
            block_arrays = []
            alpha_arrays = []
            cb_arrays = []
            cr_arrays = []
            active_block_offsets = np.zeros(5, dtype=np.int32)

            # bincount uses float64 accumulation; this matches the old kernel's
            # double-precision scalar accumulators and avoids visible chroma drift.
            alpha_weights = active_alpha.astype(np.float64)
            cb_weights = cb_values.astype(np.float64) * alpha_weights
            cr_weights = cr_values.astype(np.float64) * alpha_weights

            for parity_y in (0, 1):
                for parity_x in (0, 1):
                    local_bx = (parity_x + xs) // 2
                    local_by = (parity_y + ys) // 2
                    keys = local_by.astype(np.int64) * block_stride + local_bx
                    unique_keys, inverse = np.unique(keys, return_inverse=True)

                    blocks = np.empty((unique_keys.size, 2), dtype=np.int32)
                    blocks[:, 0] = (unique_keys % block_stride).astype(np.int32)
                    blocks[:, 1] = (unique_keys // block_stride).astype(np.int32)

                    block_arrays.append(blocks)
                    alpha_arrays.append(np.bincount(inverse, weights=alpha_weights).astype(np.uint16))
                    cb_arrays.append(np.bincount(inverse, weights=cb_weights))
                    cr_arrays.append(np.bincount(inverse, weights=cr_weights))
                    active_block_offsets[len(block_arrays)] = active_block_offsets[len(block_arrays) - 1] + unique_keys.size

            active_blocks = np.ascontiguousarray(np.concatenate(block_arrays, axis=0), dtype=np.int32)
            active_uv_alpha = np.ascontiguousarray(np.concatenate(alpha_arrays), dtype=np.uint16)
            active_uv_cb_premul = np.ascontiguousarray(np.concatenate(cb_arrays), dtype=np.float64)
            active_uv_cr_premul = np.ascontiguousarray(np.concatenate(cr_arrays), dtype=np.float64)

        return OverlayParams(
            size=Area(width=width, height=height),
            bgra=np.ascontiguousarray(overlay),
            active_x=xs,
            active_y=ys,
            active_alpha=active_alpha,
            active_y_premul=active_y_premul,
            active_blocks=active_blocks,
            active_block_offsets=np.ascontiguousarray(active_block_offsets),
            active_uv_alpha=active_uv_alpha,
            active_uv_cb_premul=active_uv_cb_premul,
            active_uv_cr_premul=active_uv_cr_premul,
        )

    def _choose_chunks(self, line_counts_lim: Tuple[int, int] = (12, 48)) -> None:
        self._chunks.clear()
        for _ in range(self._length):
            chosen_lang: str = random.choice(self._langs)
            self._chunks.append((chosen_lang, self._get_random_code_chunk(f"{self._base_code_dir_path}/{chosen_lang}.allcodestringsdump", Convertors.randint(line_counts_lim))))

    def generate_code_imgs(self, frame_data: Union[str, Tuple[int, int]], scale_lim: Tuple[float, float] = (1.0, 1.0), line_counts_lim: Tuple[int, int] = (12, 48)) -> None:
        self._choose_chunks(line_counts_lim)
        self._overlays_params.clear()
        if isinstance(frame_data, str):
            font_size_lim = self._FONT_LIMS.get(frame_data, self._FONT_LIMS["HD"])
        else:
            font_size_lim = frame_data
        for lang, chunk in self._chunks:
            font_size: int = Convertors.randint(font_size_lim)
            style_preset: str = random.choice(self._STYLES_PRESETS)
            image = self._highlighted_code_image(chunk, lang, style_preset, font_size, (255, 255, 255))
            params = self._prepare_overlay_params(image, Convertors.randfloat(scale_lim))
            self._overlays_params.append(params)

    def get_next_params_list(self, count: int) -> List[OverlayParams]:
        if count >= len(self._overlays_params):
            return self._overlays_params
        return random.sample(self._overlays_params, count)


# Fused CUDA preview path for 2x downscaling of NV12 frames.
# It performs 2x2 area averaging, the same limited-range LUT mapping used by
# the CPU path, and NV12->BGR conversion in one GPU kernel.
@cuda.jit
def _nv12_preview_cuda_kernel(y_src, uv_src, y_lut, uv_lut, bgr_dst, src_h, src_w):
    x, y = cuda.grid(2)
    out_h = src_h // 2
    out_w = src_w // 2
    if x >= out_w or y >= out_h:
        return

    # INTER_AREA for an exact 2:1 resize: average the corresponding 2x2 block.
    y_sum = (int(y_src[2*y, 2*x]) + int(y_src[2*y, 2*x+1]) +
             int(y_src[2*y+1, 2*x]) + int(y_src[2*y+1, 2*x+1]))
    yy = (y_sum + 2) // 4
    uv_y = y // 2
    uv_x = x // 2
    # The UV plane is also downscaled 2:1; average a 2x2 block of UV samples.
    u_sum = (int(uv_src[2*uv_y, 2*uv_x, 0]) + int(uv_src[2*uv_y, 2*uv_x+1, 0]) +
             int(uv_src[2*uv_y+1, 2*uv_x, 0]) + int(uv_src[2*uv_y+1, 2*uv_x+1, 0]))
    v_sum = (int(uv_src[2*uv_y, 2*uv_x, 1]) + int(uv_src[2*uv_y, 2*uv_x+1, 1]) +
             int(uv_src[2*uv_y+1, 2*uv_x, 1]) + int(uv_src[2*uv_y+1, 2*uv_x+1, 1]))
    uu = u_sum // 4
    u_rem = u_sum & 3
    if u_rem > 2 or (u_rem == 2 and (uu & 1)):
        uu += 1
    vv = v_sum // 4
    v_rem = v_sum & 3
    if v_rem > 2 or (v_rem == 2 and (vv & 1)):
        vv += 1

    # LUTs are generated with NumPy's exact np.rint behavior on the host.
    y_limited = int(y_lut[yy])
    u_limited = int(uv_lut[uu])
    v_limited = int(uv_lut[vv])
    if y_limited < 16: y_limited = 16
    if y_limited > 235: y_limited = 235
    if u_limited < 16: u_limited = 16
    if u_limited > 240: u_limited = 240
    if v_limited < 16: v_limited = 16
    if v_limited > 240: v_limited = 240

    c = y_limited - 16
    d = u_limited - 128
    e = v_limited - 128
    # OpenCV-style 20-bit fixed-point BT.601 limited-range coefficients.
    b = (1220542*c + 2116026*d + 524288) >> 20
    g = (1220542*c - 409993*d - 852492*e + 524288) >> 20
    r = (1220542*c + 1673527*e + 524288) >> 20
    if b < 0: b = 0
    if b > 255: b = 255
    if g < 0: g = 0
    if g > 255: g = 255
    if r < 0: r = 0
    if r > 255: r = 255
    bgr_dst[y, x, 0] = b
    bgr_dst[y, x, 1] = g
    bgr_dst[y, x, 2] = r


class _CudaNv12Preview:
    """Persistent CUDA buffers and fused NV12 -> half-size BGR conversion."""
    def __init__(self, height: int, width: int):
        if height % 4 or width % 4:
            raise ValueError("CUDA 2x NV12 preview requires dimensions divisible by 4")
        if not cuda.is_available():
            raise RuntimeError("Numba CUDA runtime/device is unavailable")
        self.height = height
        self.width = width
        self.stream = cuda.stream()
        self.d_y = cuda.device_array((height, width), dtype=np.uint8, stream=self.stream)
        self.d_uv = cuda.device_array((height // 2, width // 2, 2), dtype=np.uint8, stream=self.stream)
        values = np.arange(256, dtype=np.float32)
        y_lut = np.clip(np.rint(values * (219.0 / 255.0) + 16.0), 16, 235).astype(np.uint8)
        uv_lut = np.clip(np.rint((values - 128.0) * (224.0 / 255.0) + 128.0), 16, 240).astype(np.uint8)
        self.d_y_lut = cuda.to_device(y_lut, stream=self.stream)
        self.d_uv_lut = cuda.to_device(uv_lut, stream=self.stream)
        self.host_bgr = np.empty((height // 2, width // 2, 3), dtype=np.uint8)
        self.d_bgr = cuda.device_array(self.host_bgr.shape, dtype=np.uint8, stream=self.stream)
        self.grid = ((width // 2 + 31) // 32, (height // 2 + 7) // 8)

    def convert(self, y_plane: np.ndarray, uv_plane: np.ndarray) -> np.ndarray:
        self.d_y.copy_to_device(y_plane, stream=self.stream)
        self.d_uv.copy_to_device(uv_plane, stream=self.stream)
        _nv12_preview_cuda_kernel[self.grid, (32, 8), self.stream](
            self.d_y, self.d_uv, self.d_y_lut, self.d_uv_lut,
            self.d_bgr, self.height, self.width
        )
        self.d_bgr.copy_to_host(self.host_bgr, stream=self.stream)
        self.stream.synchronize()
        return self.host_bgr


# ---------------------------------------------------------------------------
# CUDA NV12 compositor. Overlay metadata is uploaded only when an overlay set
# changes; each frame updates positions and launches one fused Y+UV kernel per
# layer (rather than separate luma and chroma launches).
# ---------------------------------------------------------------------------
@cuda.jit
def _cuda_blend_nv12_luma(y_dst, active_x, active_y, active_alpha, active_y_premul, x, y):
    i = cuda.grid(1)
    if i < active_x.size:
        px = x + active_x[i]
        py = y + active_y[i]
        if 0 <= px < y_dst.shape[1] and 0 <= py < y_dst.shape[0]:
            alpha = int(active_alpha[i])
            old_y = int(y_dst[py, px])
            value = (active_y_premul[i] + old_y * (255 - alpha) + 127.0) / 255.0
            y_dst[py, px] = int(value)


@cuda.jit
def _cuda_blend_nv12_chroma(uv_dst, active_blocks, active_block_offsets,
                            active_uv_alpha, active_uv_cb_premul,
                            active_uv_cr_premul, x, y, start, end):
    i = start + cuda.grid(1)
    if i < end:
        bx = x // 2 + active_blocks[i, 0]
        by = y // 2 + active_blocks[i, 1]
        if 0 <= bx < uv_dst.shape[1] and 0 <= by < uv_dst.shape[0]:
            alpha_sum = int(active_uv_alpha[i])
            old_u = float(uv_dst[by, bx, 0])
            old_v = float(uv_dst[by, bx, 1])
            alpha_quarter = alpha_sum * 0.25
            inv_alpha = 255.0 - alpha_quarter
            new_u = (active_uv_cb_premul[i] * 0.25 + old_u * inv_alpha + 127.0) / 255.0
            new_v = (active_uv_cr_premul[i] * 0.25 + old_v * inv_alpha + 127.0) / 255.0
            uv_dst[by, bx, 0] = int(new_u)
            uv_dst[by, bx, 1] = int(new_v)


@cuda.jit
def _cuda_blend_nv12_layer_fused(y_dst, uv_dst, active_x, active_y, active_alpha,
                                active_y_premul, active_blocks, active_uv_alpha,
                                active_uv_cb_premul, active_uv_cr_premul,
                                x, y, uv_start, uv_count, y_count):
    """Blend one overlay into both NV12 planes with a single kernel launch.

    Luma and chroma use disjoint output allocations, so one launch can process
    their independent sparse work queues. Launches remain ordered per overlay
    on the compositor stream, preserving the original alpha-compositing order
    when overlays overlap.
    """
    i = cuda.grid(1)
    if i < y_count:
        px = x + active_x[i]
        py = y + active_y[i]
        if 0 <= px < y_dst.shape[1] and 0 <= py < y_dst.shape[0]:
            alpha = int(active_alpha[i])
            old_y = int(y_dst[py, px])
            value = (active_y_premul[i] + old_y * (255 - alpha) + 127.0) / 255.0
            y_dst[py, px] = int(value)
        return

    chroma_i = i - y_count
    if chroma_i < uv_count:
        data_i = uv_start + chroma_i
        bx = x // 2 + active_blocks[data_i, 0]
        by = y // 2 + active_blocks[data_i, 1]
        if 0 <= bx < uv_dst.shape[1] and 0 <= by < uv_dst.shape[0]:
            alpha_sum = int(active_uv_alpha[data_i])
            old_u = float(uv_dst[by, bx, 0])
            old_v = float(uv_dst[by, bx, 1])
            alpha_quarter = alpha_sum * 0.25
            inv_alpha = 255.0 - alpha_quarter
            new_u = (active_uv_cb_premul[data_i] * 0.25 + old_u * inv_alpha + 127.0) / 255.0
            new_v = (active_uv_cr_premul[data_i] * 0.25 + old_v * inv_alpha + 127.0) / 255.0
            uv_dst[by, bx, 0] = int(new_u)
            uv_dst[by, bx, 1] = int(new_v)


@cuda.jit
def _cuda_copy_strided_plane_2d(src, dst, height, width):
    """Copy a 2D CUDA view into a contiguous destination, honoring source strides."""
    x, y = cuda.grid(2)
    if x < width and y < height:
        dst[y, x] = src[y, x]


@cuda.jit
def _cuda_copy_strided_uv_3d(src, dst, height, width):
    """Copy interleaved UV samples from a possibly pitched CUDA view."""
    x, y = cuda.grid(2)
    if x < width and y < height:
        dst[y, x, 0] = src[y, x, 0]
        dst[y, x, 1] = src[y, x, 1]


@cuda.jit
def _cuda_nv12_resize_y(y_src, y_dst, src_h, src_w, half_scale):
    x, y = cuda.grid(2)
    out_w = src_w // 2 if half_scale else src_w
    out_h = src_h // 2 if half_scale else src_h
    if x >= out_w or y >= out_h:
        return
    if half_scale:
        total = (int(y_src[2*y, 2*x]) + int(y_src[2*y, 2*x+1]) +
                 int(y_src[2*y+1, 2*x]) + int(y_src[2*y+1, 2*x+1]))
        averaged = total // 4
        remainder = total & 3
        if remainder > 2 or (remainder == 2 and (averaged & 1)):
            averaged += 1
        y_dst[y, x] = averaged
    else:
        y_dst[y, x] = y_src[y, x]


@cuda.jit
def _cuda_nv12_deinterleave_uv(uv_src, u_dst, v_dst, src_uv_h, src_uv_w, half_scale):
    x, y = cuda.grid(2)
    out_w = src_uv_w // 2 if half_scale else src_uv_w
    out_h = src_uv_h // 2 if half_scale else src_uv_h
    if x >= out_w or y >= out_h:
        return
    if half_scale:
        u_sum = (int(uv_src[2*y, 2*x, 0]) + int(uv_src[2*y, 2*x+1, 0]) +
                 int(uv_src[2*y+1, 2*x, 0]) + int(uv_src[2*y+1, 2*x+1, 0]))
        v_sum = (int(uv_src[2*y, 2*x, 1]) + int(uv_src[2*y, 2*x+1, 1]) +
                 int(uv_src[2*y+1, 2*x, 1]) + int(uv_src[2*y+1, 2*x+1, 1]))
        u_avg = u_sum // 4
        u_rem = u_sum & 3
        if u_rem > 2 or (u_rem == 2 and (u_avg & 1)):
            u_avg += 1
        v_avg = v_sum // 4
        v_rem = v_sum & 3
        if v_rem > 2 or (v_rem == 2 and (v_avg & 1)):
            v_avg += 1
        u_dst[y, x] = u_avg
        v_dst[y, x] = v_avg
    else:
        u_dst[y, x] = uv_src[y, x, 0]
        v_dst[y, x] = uv_src[y, x, 1]


class _CudaOverlayData:
    __slots__ = ("params", "active_x", "active_y", "active_alpha", "active_y_premul",
                 "active_blocks", "active_block_offsets", "active_uv_alpha",
                 "active_uv_cb_premul", "active_uv_cr_premul")

    def __init__(self, params: OverlayParams, stream):
        self.params = params  # Keep the source arrays alive with the device copy.
        self.active_x = cuda.to_device(params.active_x, stream=stream)
        self.active_y = cuda.to_device(params.active_y, stream=stream)
        self.active_alpha = cuda.to_device(params.active_alpha, stream=stream)
        self.active_y_premul = cuda.to_device(params.active_y_premul, stream=stream)
        self.active_blocks = cuda.to_device(params.active_blocks, stream=stream)
        self.active_block_offsets = cuda.to_device(params.active_block_offsets, stream=stream)
        self.active_uv_alpha = cuda.to_device(params.active_uv_alpha, stream=stream)
        self.active_uv_cb_premul = cuda.to_device(params.active_uv_cb_premul, stream=stream)
        self.active_uv_cr_premul = cuda.to_device(params.active_uv_cr_premul, stream=stream)


class _CudaNV12Compositor:
    """CUDA compositor for host NV12 or externally-owned CUDA NV12 surfaces.

    Device path: cached overlay buffers + one fused Y/UV kernel launch per
    overlay, ordered on one non-default stream. Host path remains compatibility
    only and necessarily uploads/downloads the NV12 planes.
    """
    def __init__(self):
        if not cuda.is_available():
            raise RuntimeError("CUDA compositor requested, but Numba reports no CUDA device")
        self.stream = cuda.stream()
        self._overlay_cache: Dict[int, _CudaOverlayData] = {}
        self.d_y = None
        self.d_uv = None
        self._host_shape = None
        self.last_upload_seconds = 0.0
        self.last_kernel_seconds = 0.0
        self.last_download_seconds = 0.0
        device_name = "CUDA device initialized"
        if hasattr(cuda, "get_current_device"):
            name = cuda.get_current_device().name
            device_name = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
        print(f"CUDA compositor: ACTIVE; device={device_name}")

    def _overlay(self, params: OverlayParams) -> _CudaOverlayData:
        key = id(params)
        cached = self._overlay_cache.get(key)
        if cached is None or cached.params is not params:
            cached = _CudaOverlayData(params, self.stream)
            self._overlay_cache[key] = cached
        return cached

    def _apply_device(self, y_device, uv_device, layers):
        threads = 256
        for params, x, y in layers:
            count_y = int(params.active_x.size)
            if count_y == 0:
                continue
            d = self._overlay(params)
            parity = (int(y) & 1) * 2 + (int(x) & 1)
            start = int(params.active_block_offsets[parity])
            end = int(params.active_block_offsets[parity + 1])
            count_uv = end - start
            work_items = count_y + count_uv
            _cuda_blend_nv12_layer_fused[(work_items + threads - 1) // threads, threads, self.stream](
                y_device, uv_device, d.active_x, d.active_y, d.active_alpha,
                d.active_y_premul, d.active_blocks, d.active_uv_alpha,
                d.active_uv_cb_premul, d.active_uv_cr_premul,
                int(x), int(y), start, count_uv, count_y,
            )
        self.stream.synchronize()

    def apply_device(self, y_device, uv_device, layers):
        # Decoded frames are produced by PyNvVideoCodec in the same primary
        # CUDA context. Synchronize the producer before modifying its surface.
        cuda.synchronize()
        started = time.perf_counter()
        self._apply_device(y_device, uv_device, layers)
        self.last_kernel_seconds = time.perf_counter() - started
        self.last_upload_seconds = 0.0
        self.last_download_seconds = 0.0

    def apply_host(self, y_host: np.ndarray, uv_host: np.ndarray, layers):
        shape = (y_host.shape, uv_host.shape)
        if self._host_shape != shape:
            self.d_y = cuda.device_array(y_host.shape, dtype=np.uint8, stream=self.stream)
            self.d_uv = cuda.device_array(uv_host.shape, dtype=np.uint8, stream=self.stream)
            self._host_shape = shape
        started = time.perf_counter()
        self.d_y.copy_to_device(y_host, stream=self.stream)
        self.d_uv.copy_to_device(uv_host, stream=self.stream)
        self.stream.synchronize()
        self.last_upload_seconds = time.perf_counter() - started
        started = time.perf_counter()
        self._apply_device(self.d_y, self.d_uv, layers)
        self.last_kernel_seconds = time.perf_counter() - started
        started = time.perf_counter()
        self.d_y.copy_to_host(y_host, stream=self.stream)
        self.d_uv.copy_to_host(uv_host, stream=self.stream)
        self.stream.synchronize()
        self.last_download_seconds = time.perf_counter() - started


class _CudaNv12IYUVPreview:
    """CUDA NV12 resize + UV deinterleave for SDL's planar IYUV texture."""
    def __init__(self, height: int, width: int, preview_scale: float):
        if preview_scale not in (0.5, 1.0):
            raise ValueError("CUDA IYUV preview currently supports preview_scale=0.5 or 1.0")
        if height % 2 or width % 2 or (preview_scale == 0.5 and (height % 4 or width % 4)):
            raise ValueError("NV12 CUDA preview dimensions are incompatible with the requested scale")
        if not cuda.is_available():
            raise RuntimeError("CUDA preview requested, but Numba reports no CUDA device")
        self.height, self.width = height, width
        self.half_scale = preview_scale == 0.5
        self.out_h = height // 2 if self.half_scale else height
        self.out_w = width // 2 if self.half_scale else width
        self.stream = cuda.stream()
        self.d_y_src = cuda.device_array((height, width), dtype=np.uint8, stream=self.stream)
        self.d_uv_src = cuda.device_array((height // 2, width // 2, 2), dtype=np.uint8, stream=self.stream)
        self.d_y_out = cuda.device_array((self.out_h, self.out_w), dtype=np.uint8, stream=self.stream)
        self.d_u_out = cuda.device_array((self.out_h // 2, self.out_w // 2), dtype=np.uint8, stream=self.stream)
        self.d_v_out = cuda.device_array((self.out_h // 2, self.out_w // 2), dtype=np.uint8, stream=self.stream)
        self.host_y = np.empty((self.out_h, self.out_w), dtype=np.uint8)
        self.host_u = np.empty((self.out_h // 2, self.out_w // 2), dtype=np.uint8)
        self.host_v = np.empty_like(self.host_u)
        self.grid_y = ((self.out_w + 31) // 32, (self.out_h + 7) // 8)
        self.grid_uv = ((self.out_w // 2 + 31) // 32, (self.out_h // 2 + 7) // 8)
        print(f"CUDA preview: ACTIVE; mode=NV12->IYUV; scale={preview_scale}; output={self.out_w}x{self.out_h}")

    def convert(self, frame):
        """Convert one NV12 frame using converter-owned, contiguous CUDA buffers.

        PyNvVideoCodec surfaces are externally owned and may be recycled as soon
        as the preview worker releases its frame wrapper. Never run preview
        kernels directly against those surfaces: first make a D2D copy into
        persistent buffers owned by this converter, then synchronize before
        allowing the caller to release the decoder frame.
        """
        if isinstance(frame, _CudaNV12Frame):
            y_src, uv_src = frame.y_device, frame.uv_device
            if tuple(y_src.shape) != (self.height, self.width):
                raise ValueError(
                    f"CUDA preview Y shape mismatch: got {y_src.shape}, "
                    f"expected {(self.height, self.width)}"
                )
            if tuple(uv_src.shape) != (self.height // 2, self.width // 2, 2):
                raise ValueError(
                    f"CUDA preview UV shape mismatch: got {uv_src.shape}, "
                    f"expected {(self.height // 2, self.width // 2, 2)}"
                )
            if y_src.dtype != np.uint8 or uv_src.dtype != np.uint8:
                raise TypeError(
                    f"CUDA preview expects uint8 NV12 planes, got "
                    f"Y={y_src.dtype}, UV={uv_src.dtype}"
                )

            # NVDEC writes on its own stream/context integration. Wait for the
            # producer before reading its external surface.
            cuda.synchronize()

            # Do not use DeviceNDArray.copy_to_device() for these external views:
            # PyNvVideoCodec can expose pitched/strided CUDA arrays for which
            # Numba's D2D memcpy path rejects the layout (CUDA_ERROR_INVALID_VALUE).
            # Element-wise kernels use the actual CUDA-array-interface strides.
            copy_grid_y = ((self.width + 31) // 32, (self.height + 7) // 8)
            copy_grid_uv = ((self.width // 2 + 31) // 32,
                            (self.height // 2 + 7) // 8)
            try:
                _cuda_copy_strided_plane_2d[copy_grid_y, (32, 8), self.stream](
                    y_src, self.d_y_src, self.height, self.width
                )
                # Synchronize separately to identify which external plane
                # access faults. A single sync after both kernels obscures it.
                self.stream.synchronize()
            except Exception as exc:
                raise RuntimeError(
                    "CUDA preview Y-plane strided copy failed; "
                    f"shape={getattr(y_src, 'shape', None)}, "
                    f"strides={getattr(y_src, 'strides', None)}, "
                    f"dtype={getattr(y_src, 'dtype', None)}, "
                    f"cuda_interface={getattr(y_src, '__cuda_array_interface__', None)}"
                ) from exc

            try:
                _cuda_copy_strided_uv_3d[copy_grid_uv, (32, 8), self.stream](
                    uv_src, self.d_uv_src, self.height // 2, self.width // 2
                )
                self.stream.synchronize()
            except Exception as exc:
                raise RuntimeError(
                    "CUDA preview UV-plane strided copy failed; "
                    f"shape={getattr(uv_src, 'shape', None)}, "
                    f"strides={getattr(uv_src, 'strides', None)}, "
                    f"dtype={getattr(uv_src, 'dtype', None)}, "
                    f"cuda_interface={getattr(uv_src, '__cuda_array_interface__', None)}"
                ) from exc

            # This is the ownership boundary: after both copies complete, the
            # decoder surface is no longer referenced by in-flight preview work.
            y_src, uv_src = self.d_y_src, self.d_uv_src
        else:
            y_src, uv_src = frame[0], frame[1]
            if tuple(y_src.shape) != (self.height, self.width):
                raise ValueError(
                    f"Host preview Y shape mismatch: got {y_src.shape}, "
                    f"expected {(self.height, self.width)}"
                )
            if tuple(uv_src.shape) != (self.height // 2, self.width // 2, 2):
                raise ValueError(
                    f"Host preview UV shape mismatch: got {uv_src.shape}, "
                    f"expected {(self.height // 2, self.width // 2, 2)}"
                )
            self.d_y_src.copy_to_device(y_src, stream=self.stream)
            self.d_uv_src.copy_to_device(uv_src, stream=self.stream)

        _cuda_nv12_resize_y[self.grid_y, (32, 8), self.stream](
            y_src, self.d_y_out, self.height, self.width, self.half_scale
        )
        _cuda_nv12_deinterleave_uv[self.grid_uv, (32, 8), self.stream](
            uv_src, self.d_u_out, self.d_v_out,
            self.height // 2, self.width // 2, self.half_scale
        )
        self.d_y_out.copy_to_host(self.host_y, stream=self.stream)
        self.d_u_out.copy_to_host(self.host_u, stream=self.stream)
        self.d_v_out.copy_to_host(self.host_v, stream=self.stream)
        self.stream.synchronize()
        return self.host_y, self.host_u, self.host_v

    def close(self):
        """Synchronize and release converter-owned CUDA allocations."""
        try:
            self.stream.synchronize()
        finally:
            self.d_y_src = None
            self.d_uv_src = None
            self.d_y_out = None
            self.d_u_out = None
            self.d_v_out = None
            self.host_y = None
            self.host_u = None
            self.host_v = None
            self.stream = None


class _NV12Frame(tuple):
    """Tuple-compatible NV12 frame whose FFmpeg buffer can be leased to preview."""
    def __new__(cls, y_plane, uv_plane, raw_buffer, release_callback):
        obj = super().__new__(cls, (y_plane, uv_plane))
        obj._raw_buffer = raw_buffer
        obj._release_callback = release_callback
        obj._transferred = False
        obj._released = False
        return obj

    def transfer(self):
        if self._released:
            raise RuntimeError("Cannot transfer an already released NV12 frame")
        self._transferred = True
        return self

    def release(self):
        if not self._released:
            self._released = True
            self._release_callback(self._raw_buffer)


class _CudaArrayInterfaceView:
    """Strided CUDA view over another CUDA allocation without copying its data."""
    def __init__(self, base, shape, strides, offset_bytes: int = 0):
        interface = base.__cuda_array_interface__
        pointer = int(interface["data"][0]) + int(offset_bytes)
        self.base = base  # keep the PyNvVideoCodec/Numba owner alive
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": tuple(int(v) for v in shape),
            "strides": tuple(int(v) for v in strides),
            "typestr": interface["typestr"],
            "data": (pointer, bool(interface["data"][1])),
            "stream": interface.get("stream", None),
        }


class _CudaNV12Frame:
    """A PyNvVideoCodec NV12 frame kept in CUDA memory; retain every exported view."""
    def __init__(self, y_device, uv_device, source_frame, plane_owners=(), source_views=()):
        self.y_device = y_device
        self.uv_device = uv_device
        self.source_frame = source_frame  # retain NVDEC surface until consumers release this wrapper
        self.plane_owners = tuple(plane_owners)
        # Keep the objects returned by DecodedFrame.cuda() alive as well as the
        # Numba adapters. Some PyNvVideoCodec versions tie exported plane-view
        # lifetime to these objects, not only to DecodedFrame.
        self.source_views = tuple(source_views)
        self.shape = tuple(y_device.shape[:2])
        # Set only after the CUDA compositor has synchronized its output stream.
        # The D3D11 presenter can then avoid a second device-wide synchronization.
        self._cuda_ready = False

    def __getitem__(self, index):
        if index == 0:
            return self.y_device
        if index == 1:
            return self.uv_device
        raise IndexError(index)

    def __iter__(self):
        yield self.y_device
        yield self.uv_device


class _SDL2YUVRenderer:
    """Direct SDL2 YUV texture presenter.

    Prefers SDL_PIXELFORMAT_NV12 + SDL_UpdateNVTexture (no CPU UV deinterleave).
    Falls back to SDL_PIXELFORMAT_IYUV + SDL_UpdateYUVTexture when the renderer
    does not advertise NV12 support. YUV-to-RGB conversion is performed by SDL's
    renderer/backend during RenderCopy.
    """
    SDL_INIT_VIDEO = 0x00000020
    SDL_WINDOWPOS_CENTERED = 0x2FFF0000
    SDL_WINDOW_SHOWN = 0x00000004
    SDL_WINDOW_RESIZABLE = 0x00000020
    SDL_RENDERER_ACCELERATED = 0x00000002
    SDL_TEXTUREACCESS_STREAMING = 1
    SDL_PIXELFORMAT_IYUV = 0x56555949
    SDL_PIXELFORMAT_NV12 = 0x3231564E
    SDL_QUIT = 0x100
    SDL_KEYDOWN = 0x300

    class _RendererInfo(__import__("ctypes").Structure):
        _fields_ = [
            ("name", __import__("ctypes").c_char_p),
            ("flags", __import__("ctypes").c_uint),
            ("num_texture_formats", __import__("ctypes").c_uint),
            ("texture_formats", __import__("ctypes").c_uint * 16),
            ("max_texture_width", __import__("ctypes").c_int),
            ("max_texture_height", __import__("ctypes").c_int),
        ]

    class _Rect(__import__("ctypes").Structure):
        _fields_ = [
            ("x", __import__("ctypes").c_int),
            ("y", __import__("ctypes").c_int),
            ("w", __import__("ctypes").c_int),
            ("h", __import__("ctypes").c_int),
        ]

    def __init__(self, title: str, width: int, height: int, prefer_iyuv: bool = False):
        import ctypes
        import ctypes.util
        import pygame
        from pathlib import Path

        self.ctypes = ctypes
        self.width = width
        self.height = height
        self.last_key = -1
        self.u_plane = None
        self.v_plane = None
        self.window = None
        self.renderer = None
        self.texture = None
        self.initialized = False

        # pygame-ce wheels ship SDL2 beside the pygame extension modules on
        # Windows. On Linux/macOS, fall back to the system SDL2 shared library.
        candidates = []
        package_dir = Path(pygame.__file__).resolve().parent
        for pattern in ("SDL2.dll", "libSDL2-2.0.so.0", "libSDL2.dylib"):
            candidates.extend(package_dir.rglob(pattern))
        library_path = str(candidates[0]) if candidates else ctypes.util.find_library("SDL2-2.0")
        if not library_path:
            library_path = ctypes.util.find_library("SDL2")
        if not library_path:
            raise RuntimeError("Could not locate the SDL2 shared library")
        loader = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL
        self.sdl = loader(library_path)

        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_char_p = ctypes.c_char_p
        self.sdl.SDL_Init.argtypes = [c_uint]
        self.sdl.SDL_Init.restype = c_int
        self.sdl.SDL_QuitSubSystem.argtypes = [c_uint]
        self.sdl.SDL_CreateWindow.argtypes = [c_char_p, c_int, c_int, c_int, c_int, c_uint]
        self.sdl.SDL_CreateWindow.restype = c_void_p
        self.sdl.SDL_CreateRenderer.argtypes = [c_void_p, c_int, c_uint]
        self.sdl.SDL_CreateRenderer.restype = c_void_p
        self.sdl.SDL_GetRendererInfo.argtypes = [c_void_p, ctypes.POINTER(self._RendererInfo)]
        self.sdl.SDL_GetRendererInfo.restype = c_int
        self.sdl.SDL_CreateTexture.argtypes = [c_void_p, c_uint, c_int, c_int, c_int]
        self.sdl.SDL_CreateTexture.restype = c_void_p
        self.sdl.SDL_UpdateNVTexture.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_void_p, c_int]
        self.sdl.SDL_UpdateNVTexture.restype = c_int
        self.sdl.SDL_UpdateYUVTexture.argtypes = [
            c_void_p, c_void_p, c_void_p, c_int, c_void_p, c_int, c_void_p, c_int
        ]
        self.sdl.SDL_UpdateYUVTexture.restype = c_int
        self.sdl.SDL_RenderClear.argtypes = [c_void_p]
        self.sdl.SDL_RenderClear.restype = c_int
        self.sdl.SDL_RenderCopy.argtypes = [c_void_p, c_void_p, c_void_p, ctypes.POINTER(self._Rect)]
        self.sdl.SDL_RenderCopy.restype = c_int
        self.sdl.SDL_RenderPresent.argtypes = [c_void_p]
        self.sdl.SDL_GetWindowSize.argtypes = [c_void_p, ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
        self.sdl.SDL_PollEvent.argtypes = [c_void_p]
        self.sdl.SDL_PollEvent.restype = c_int
        self.sdl.SDL_DestroyTexture.argtypes = [c_void_p]
        self.sdl.SDL_DestroyRenderer.argtypes = [c_void_p]
        self.sdl.SDL_DestroyWindow.argtypes = [c_void_p]
        self.sdl.SDL_GetError.restype = c_char_p

        if self.sdl.SDL_Init(self.SDL_INIT_VIDEO) != 0:
            raise RuntimeError(self._error("SDL_Init"))
        self.initialized = True
        self.window = self.sdl.SDL_CreateWindow(
            title.encode("utf-8"), self.SDL_WINDOWPOS_CENTERED, self.SDL_WINDOWPOS_CENTERED,
            width, height, self.SDL_WINDOW_SHOWN | self.SDL_WINDOW_RESIZABLE
        )
        if not self.window:
            self.close()
            raise RuntimeError(self._error("SDL_CreateWindow"))

        self.renderer = self.sdl.SDL_CreateRenderer(
            self.window, -1, self.SDL_RENDERER_ACCELERATED
        )
        if not self.renderer:
            self.close()
            raise RuntimeError(self._error("SDL_CreateRenderer(accelerated)"))

        info = self._RendererInfo()
        if self.sdl.SDL_GetRendererInfo(self.renderer, ctypes.byref(info)) != 0:
            self.close()
            raise RuntimeError(self._error("SDL_GetRendererInfo"))
        formats = [info.texture_formats[i] for i in range(min(info.num_texture_formats, 16))]
        if prefer_iyuv and self.SDL_PIXELFORMAT_IYUV in formats:
            self.pixel_format = self.SDL_PIXELFORMAT_IYUV
            self.mode = "IYUV"
            self.u_plane = np.empty((height // 2, width // 2), dtype=np.uint8)
            self.v_plane = np.empty((height // 2, width // 2), dtype=np.uint8)
        elif not prefer_iyuv and self.SDL_PIXELFORMAT_NV12 in formats and hasattr(self.sdl, "SDL_UpdateNVTexture"):
            self.pixel_format = self.SDL_PIXELFORMAT_NV12
            self.mode = "NV12"
        elif self.SDL_PIXELFORMAT_IYUV in formats:
            self.pixel_format = self.SDL_PIXELFORMAT_IYUV
            self.mode = "IYUV"
            self.u_plane = np.empty((height // 2, width // 2), dtype=np.uint8)
            self.v_plane = np.empty((height // 2, width // 2), dtype=np.uint8)
        else:
            supported = ", ".join(f"0x{x:08X}" for x in formats)
            self.close()
            raise RuntimeError(f"SDL renderer does not support NV12 or IYUV textures; formats={supported}")

        self.texture = self.sdl.SDL_CreateTexture(
            self.renderer, self.pixel_format, self.SDL_TEXTUREACCESS_STREAMING, width, height
        )
        if not self.texture:
            self.close()
            raise RuntimeError(self._error(f"SDL_CreateTexture({self.mode})"))

        renderer_name = info.name.decode("utf-8", "replace") if info.name else "unknown"
        self.renderer_info = (
            f"{renderer_name}; mode={self.mode}; "
            f"max_texture={info.max_texture_width}x{info.max_texture_height}"
        )

    def _error(self, operation):
        message = self.sdl.SDL_GetError()
        detail = message.decode("utf-8", "replace") if message else "unknown SDL error"
        return f"{operation} failed: {detail}"

    def update(self, y_plane, uv_plane=None, u_plane=None, v_plane=None):
        c_void_p = self.ctypes.c_void_p
        y_ptr = c_void_p(int(y_plane.ctypes.data))
        if self.mode == "NV12":
            if uv_plane is None:
                raise ValueError("NV12 texture update requires an interleaved UV plane")
            uv_ptr = c_void_p(int(uv_plane.ctypes.data))
            result = self.sdl.SDL_UpdateNVTexture(
                self.texture, None, y_ptr, int(y_plane.strides[0]),
                uv_ptr, int(uv_plane.strides[0])
            )
        else:
            # CUDA preview supplies already-deinterleaved IYUV planes. The
            # legacy non-CUDA path still splits NV12 here for compatibility.
            if u_plane is None or v_plane is None:
                if uv_plane is None:
                    raise ValueError("IYUV texture update requires U/V planes")
                np.copyto(self.u_plane, uv_plane[:, :, 0])
                np.copyto(self.v_plane, uv_plane[:, :, 1])
                u_plane, v_plane = self.u_plane, self.v_plane
            result = self.sdl.SDL_UpdateYUVTexture(
                self.texture, None, y_ptr, int(y_plane.strides[0]),
                c_void_p(int(u_plane.ctypes.data)), int(u_plane.strides[0]),
                c_void_p(int(v_plane.ctypes.data)), int(v_plane.strides[0])
            )
        if result != 0:
            raise RuntimeError(self._error(f"SDL_Update{self.mode}Texture"))

    def present(self):
        self.sdl.SDL_RenderClear(self.renderer)
        out_w = self.ctypes.c_int()
        out_h = self.ctypes.c_int()
        self.sdl.SDL_GetWindowSize(self.window, self.ctypes.byref(out_w), self.ctypes.byref(out_h))
        dst = self._Rect(0, 0, out_w.value, out_h.value)
        if self.sdl.SDL_RenderCopy(self.renderer, self.texture, None, self.ctypes.byref(dst)) != 0:
            raise RuntimeError(self._error("SDL_RenderCopy"))
        self.sdl.SDL_RenderPresent(self.renderer)

    def pump_events(self):
        # SDL_Event is a union whose size is 56 bytes in SDL2 on supported
        # desktop ABIs. KeyboardEvent.keysym.sym is at byte offset 20.
        event = self.ctypes.create_string_buffer(56)
        while self.sdl.SDL_PollEvent(event):
            event_type = self.ctypes.c_uint.from_buffer(event, 0).value
            if event_type == self.SDL_QUIT:
                self.last_key = ord("q")
            elif event_type == self.SDL_KEYDOWN:
                keycode = self.ctypes.c_int.from_buffer(event, 20).value
                if keycode == ord("q") or keycode == 27:
                    self.last_key = ord("q")

    def take_key(self):
        key = self.last_key
        self.last_key = -1
        return key

    def close(self):
        if getattr(self, "texture", None):
            self.sdl.SDL_DestroyTexture(self.texture)
            self.texture = None
        if getattr(self, "renderer", None):
            self.sdl.SDL_DestroyRenderer(self.renderer)
            self.renderer = None
        if getattr(self, "window", None):
            self.sdl.SDL_DestroyWindow(self.window)
            self.window = None
        if getattr(self, "initialized", False):
            self.sdl.SDL_QuitSubSystem(self.SDL_INIT_VIDEO)
            self.initialized = False



class _D3D11CudaPreview:
    """Native D3D11 presenter with CUDA graphics interop; never reads pixels to host."""
    def __init__(self, title: str, width: int, height: int, preview_scale: float):
        import ctypes
        from pathlib import Path

        if os.name != "nt":
            raise RuntimeError("Native CUDA-D3D11 Preview is available only on Windows")
        # Ensure Numba's primary CUDA context is current on this worker thread before
        # the native bridge asks the CUDA driver to associate the D3D11 adapter.
        cuda.synchronize()
        script_dir = Path(__file__).resolve().parent
        # Support project\src\script.py + project\code_overlayer_d3d11_cuda_preview\*.dll,
        # as well as a native folder nested directly inside src/.
        candidates = [
            script_dir / "co_d3d11_cuda_preview.dll",
            script_dir / "code_overlayer_d3d11_cuda_preview" / "co_d3d11_cuda_preview.dll",
            script_dir / "lib" / "co_d3d11_cuda_preview.dll",
            script_dir.parent / "code_overlayer_d3d11_cuda_preview" / "co_d3d11_cuda_preview.dll",
        ]
        candidates.extend(
            parent / "code_overlayer_d3d11_cuda_preview" / "co_d3d11_cuda_preview.dll"
            for parent in script_dir.parents
        )
        candidates = list(dict.fromkeys(p.resolve() for p in candidates))
        dll_path = next((p for p in candidates if p.is_file()), None)
        if dll_path is None:
            searched = "\n  - ".join(str(p) for p in candidates)
            raise RuntimeError(
                "Native D3D11/CUDA bridge DLL not found. Build it with "
                "<project>\\code_overlayer_d3d11_cuda_preview\\build_windows.bat. "
                "Searched paths:\n  - " + searched
            )
        self.ctypes = ctypes
        self.lib = ctypes.WinDLL(str(dll_path))
        self.lib.co_preview_create.argtypes = [ctypes.c_wchar_p, ctypes.c_int, ctypes.c_int]
        self.lib.co_preview_create.restype = ctypes.c_void_p
        self.lib.co_preview_present.argtypes = [
            ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_int,
            ctypes.c_ulonglong, ctypes.c_int,
        ]
        self.lib.co_preview_present.restype = ctypes.c_int
        self.lib.co_preview_pump.argtypes = [ctypes.c_void_p]
        self.lib.co_preview_pump.restype = ctypes.c_int
        self.lib.co_preview_error.argtypes = [ctypes.c_void_p]
        self.lib.co_preview_error.restype = ctypes.c_char_p
        self.lib.co_preview_destroy.argtypes = [ctypes.c_void_p]
        self.lib.co_preview_destroy.restype = None
        out_w = max(2, int(round(width * preview_scale)))
        out_h = max(2, int(round(height * preview_scale)))
        out_w -= out_w % 2
        out_h -= out_h % 2
        self.width = int(width)
        self.height = int(height)
        self.handle = self.lib.co_preview_create(title, out_w, out_h)
        if not self.handle:
            raw = self.lib.co_preview_error(None)
            message = raw.decode("utf-8", "replace") if raw else "unknown native initialization error"
            raise RuntimeError(f"CUDA-D3D11 Preview initialization failed: {message}")
        self.closed = False
        print(
            f"Preview display backend: native Win32 + Direct3D 11; "
            f"CUDA shared textures={self.width}x{self.height}; window={out_w}x{out_h}"
        )
        print("GPU Preview Interop: ACTIVE; CUDA NV12 -> D3D11 textures; CPU readback=OFF")

    def _error(self, operation, code):
        raw = self.lib.co_preview_error(self.handle)
        detail = raw.decode("utf-8", "replace") if raw else "no native detail"
        return RuntimeError(f"{operation} failed ({code}): {detail}")

    @staticmethod
    def _device_plane_info(plane, channels: int):
        interface = plane.__cuda_array_interface__
        pointer = int(interface["data"][0])
        strides = interface.get("strides")
        if strides is None:
            pitch = int(plane.shape[1]) * channels
        else:
            pitch = int(strides[0])
        return pointer, pitch

    def present(self, frame):
        if self.closed:
            raise RuntimeError("D3D11 preview is already closed")
        y_plane, uv_plane = frame[0], frame[1]
        if tuple(y_plane.shape[:2]) != (self.height, self.width):
            raise ValueError(
                f"D3D11 preview Y shape mismatch: {y_plane.shape}; "
                f"expected {(self.height, self.width)}"
            )
        if tuple(uv_plane.shape[:2]) != (self.height // 2, self.width // 2):
            raise ValueError(
                f"D3D11 preview UV shape mismatch: {uv_plane.shape}; "
                f"expected {(self.height // 2, self.width // 2)}"
            )
        y_ptr, y_pitch = self._device_plane_info(y_plane, 1)
        uv_ptr, uv_pitch = self._device_plane_info(uv_plane, 2)
        # The compositor marks the frame ready after its output stream completes.
        # Decode-only frames have no such marker and still require a producer wait.
        # Avoiding this second device-wide barrier removes redundant serialization
        # from the common NVDEC -> CUDA compositor -> D3D11 path.
        if not getattr(frame, "_cuda_ready", False):
            cuda.synchronize()
        rc = self.lib.co_preview_present(self.handle, y_ptr, y_pitch, uv_ptr, uv_pitch)
        if rc != 0:
            raise self._error("CUDA -> D3D11 present", rc)

    def pump_events(self):
        if self.closed:
            return -1
        key = int(self.lib.co_preview_pump(self.handle))
        return ord("q") if key in (ord("q"), ord("Q"), 27) else -1

    def close(self):
        if not self.closed:
            self.lib.co_preview_destroy(self.handle)
            self.handle = None
            self.closed = True



class _AsyncPreviewWorker:
    """Latest-frame preview worker with leased NV12 buffers and SDL2 texture presentation."""
    def __init__(self, title: str, preview_scale: float, source_shape, use_cuda: bool = True):
        self.title = title
        self.preview_scale = preview_scale
        self.use_cuda = use_cuda
        self.cuda_converter = None
        self.cuda_failed = False
        self.cuda_preview_seconds = 0.0
        self.cuda_preview_frames = 0
        self.ready = queue.Queue(maxsize=1)
        self.free = queue.Queue(maxsize=3)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.last_key = -1
        self.error = None
        self.submitted = 0
        self.dropped = 0
        self.convert_seconds = 0.0
        self.imshow_seconds = 0.0
        self.key_seconds = 0.0
        self.displayed = 0
        self.is_nv12 = len(source_shape) == 2
        # NV12 frames from the FFmpeg reader transfer ownership of their
        # existing bytearray to this worker: no full-frame copy and no second pool.
        # Non-NV12 sources retain the bounded copy-pool path.
        if not self.is_nv12:
            for _ in range(3):
                self.free.put(np.empty(source_shape, dtype=np.uint8))
        self.display_backend = "pygame"
        self.pygame = None
        self.screen = None
        self.sdl_window = None
        self.sdl_renderer = None
        self.sdl_texture = None
        self.sdl_surface = None
        self.sdl_texture_format = None
        self.sdl_renderer_info = None
        self.sdl_yuv = None
        self.d3d11_preview = None
        self.sdl_yuv_failed = False
        self.texture_update_seconds = 0.0
        self.render_present_seconds = 0.0
        self.thread = threading.Thread(target=self._run, name="video-preview", daemon=True)
        self.thread.start()

    def submit(self, frame) -> float:
        started = time.perf_counter()
        if self.error is not None:
            raise RuntimeError("Preview worker failed") from self.error

        if self.is_nv12 and isinstance(frame, (_NV12Frame, _CudaNV12Frame)):
            # Host NV12 buffers use an explicit pool lease. CUDA frames are held
            # by object reference so the decoder surface remains alive in the worker.
            slot = frame.transfer() if isinstance(frame, _NV12Frame) else frame
        else:
            try:
                slot = self.free.get_nowait()
            except queue.Empty:
                with self.lock:
                    self.dropped += 1
                return time.perf_counter() - started
            if self.is_nv12:
                np.copyto(slot[0], frame[0])
                np.copyto(slot[1], frame[1])
            else:
                np.copyto(slot, frame)

        try:
            self.ready.put_nowait(slot)
        except queue.Full:
            try:
                stale = self.ready.get_nowait()
                self._release_slot(stale)
                with self.lock:
                    self.dropped += 1
            except queue.Empty:
                pass
            try:
                self.ready.put_nowait(slot)
            except queue.Full:
                self._release_slot(slot)
                with self.lock:
                    self.dropped += 1
                return time.perf_counter() - started
        with self.lock:
            self.submitted += 1
        return time.perf_counter() - started

    def _release_slot(self, slot):
        if isinstance(slot, _NV12Frame):
            slot.release()
        elif isinstance(slot, _CudaNV12Frame):
            # Dropping the last wrapper reference releases the PyNvVideoCodec surface.
            return
        else:
            self.free.put(slot)

    def _convert(self, frame):
        if self.is_nv12:
            y_plane, uv_plane = frame
            if self.use_cuda:
                # CUDA mode is strict: a CUDA error is surfaced by the worker;
                # do not silently benchmark a CPU fallback as if CUDA were active.
                raise RuntimeError(
                    "CUDA NV12 preview must use _CudaNv12IYUVPreview; "
                    "the legacy BGR converter is disabled in strict CUDA mode"
                )
            values = np.arange(256, dtype=np.float32)
            y_lut = np.clip(np.rint(values * (219.0 / 255.0) + 16.0), 16, 235).astype(np.uint8)
            uv_lut = np.clip(np.rint((values - 128.0) * (224.0 / 255.0) + 128.0), 16, 240).astype(np.uint8)
            if self.preview_scale == 1.0:
                y_small, uv_small = y_plane, uv_plane
            else:
                h, w = y_plane.shape
                pw = max(2, int(round(w * self.preview_scale)))
                ph = max(2, int(round(h * self.preview_scale)))
                pw -= pw % 2
                ph -= ph % 2
                y_small = cv2.resize(y_plane, (pw, ph), interpolation=cv2.INTER_AREA)
                uv_small = cv2.resize(uv_plane, (pw//2, ph//2), interpolation=cv2.INTER_AREA)
            return cv2.cvtColorTwoPlane(y_lut[y_small], uv_lut[uv_small], cv2.COLOR_YUV2BGR_NV12)
        image = frame
        if self.preview_scale != 1.0:
            h, w = image.shape[:2]
            image = cv2.resize(image, (max(1, int(round(w*self.preview_scale))),
                                      max(1, int(round(h*self.preview_scale)))), interpolation=cv2.INTER_AREA)
        return image

    def _init_display(self, preview):
        """Create an explicitly accelerated SDL2 renderer and streaming texture.

        pygame-ce exposes SDL_Renderer/SDL_Texture through pygame._sdl2.video.
        The accelerated=1 request is intentional: if SDL cannot create a
        hardware renderer, this backend is rejected instead of silently using
        a software renderer.
        """
        import pygame
        from pygame._sdl2 import video as sdl_video

        pygame.display.init()
        h, w = preview.shape[:2]

        # pygame's BGR surface wraps the existing NumPy buffer. Texture.update
        # uploads its pixels into a persistent SDL streaming texture.
        surface = pygame.image.frombuffer(preview.data, (w, h), "BGR")

        window = sdl_video.Window(self.title, size=(w, h), resizable=True)
        try:
            renderer = sdl_video.Renderer(window, accelerated=1, vsync=False)
            # pygame-ce 2.5.x exposes Texture(depth, streaming=True), not raw
            # SDL pixel-format/access arguments. A 32-bit streaming texture is
            # created by SDL; update() converts the 24-bit BGR Surface as needed.
            texture = sdl_video.Texture(renderer, (w, h), depth=32, streaming=True)
            renderer_info = renderer.get_info() if hasattr(renderer, "get_info") else None
        except Exception:
            try:
                window.destroy()
            except Exception:
                pass
            raise

        self.pygame = pygame
        self.sdl_window = window
        self.sdl_renderer = renderer
        self.sdl_texture = texture
        self.sdl_surface = surface
        self.sdl_texture_format = "32-bit streaming texture (BGR24 source surface)"
        self.sdl_renderer_info = renderer_info
        self.display_backend = "sdl2-renderer-texture"
        print("Preview display backend: SDL2 accelerated Renderer + streaming Texture (BGR24 source)")
        if renderer_info is not None:
            print(f"SDL renderer info: {renderer_info}")

    def _pump_display_events(self):
        if self.d3d11_preview is not None:
            key = self.d3d11_preview.pump_events()
            if key >= 0:
                with self.lock:
                    self.last_key = key
        elif self.sdl_yuv is not None:
            self.sdl_yuv.pump_events()
            with self.lock:
                self.last_key = self.sdl_yuv.take_key()
        elif self.pygame is not None:
            self.pygame.event.pump()
            for event in self.pygame.event.get():
                if event.type == self.pygame.QUIT:
                    with self.lock:
                        self.last_key = ord('q')
                elif event.type == self.pygame.KEYDOWN and event.key == self.pygame.K_q:
                    with self.lock:
                        self.last_key = ord('q')
        else:
            key = (cv2.pollKey() if hasattr(cv2, "pollKey") else cv2.waitKey(1)) & 0xFF
            if key != 255:
                with self.lock:
                    self.last_key = key

    def _run(self):
        try:
            while not self.stop_event.is_set() or not self.ready.empty():
                try:
                    slot = self.ready.get(timeout=0.002)
                except queue.Empty:
                    slot = None
                if slot is not None:
                    try:
                        used_yuv_texture = False
                        if self.is_nv12 and self.use_cuda and isinstance(slot, _CudaNV12Frame):
                            # Native D3D11/CUDA interop: NVDEC CUDA planes are copied
                            # device-to-device into registered D3D11 textures. The
                            # D3D11 pixel shader performs YUV->RGB; no host readback,
                            # SDL texture upload, or intermediate IYUV allocation.
                            t = time.perf_counter()
                            if self.d3d11_preview is None:
                                self.d3d11_preview = _D3D11CudaPreview(
                                    self.title, slot[0].shape[1], slot[0].shape[0],
                                    self.preview_scale
                                )
                                self.display_backend = "d3d11-cuda-interop"
                                self.sdl_renderer_info = "Direct3D 11 native presenter"
                            self.d3d11_preview.present(slot)
                            elapsed = time.perf_counter() - t
                            self.cuda_preview_seconds += elapsed
                            self.cuda_preview_frames += 1
                            with self.lock:
                                self.convert_seconds += elapsed
                                self.imshow_seconds += elapsed
                                self.displayed += 1
                            used_yuv_texture = True
                        elif self.is_nv12 and self.use_cuda:
                            # Compatibility path for host-resident NV12 decoders.
                            # The requested no-host-readback path is the CUDA NVDEC
                            # branch above; host input necessarily starts in system RAM.
                            t = time.perf_counter()
                            if self.cuda_converter is None:
                                self.cuda_converter = _CudaNv12IYUVPreview(
                                    slot[0].shape[0], slot[0].shape[1], self.preview_scale
                                )
                            preview_y, preview_u, preview_v = self.cuda_converter.convert(slot)
                            elapsed = time.perf_counter() - t
                            self.cuda_preview_seconds += elapsed
                            self.cuda_preview_frames += 1
                            out_h, out_w = preview_y.shape
                            if self.sdl_yuv is None:
                                self.sdl_yuv = _SDL2YUVRenderer(
                                    self.title, out_w, out_h, prefer_iyuv=True
                                )
                                self.display_backend = "sdl2-yuv-texture"
                                self.sdl_renderer_info = self.sdl_yuv.renderer_info
                            self.sdl_yuv.update(preview_y, None, preview_u, preview_v)
                            self.sdl_yuv.present()
                            with self.lock:
                                self.convert_seconds += elapsed
                                self.imshow_seconds += elapsed
                                self.displayed += 1
                            used_yuv_texture = True
                        elif self.is_nv12 and not self.sdl_yuv_failed:
                            if self.sdl_yuv is None:
                                self.sdl_yuv = _SDL2YUVRenderer(
                                    self.title, slot[0].shape[1], slot[0].shape[0]
                                )
                                self.display_backend = "sdl2-yuv-texture"
                                self.sdl_renderer_info = self.sdl_yuv.renderer_info
                                print(
                                    "Preview display backend: SDL2 accelerated YUV streaming Texture "
                                    f"({self.sdl_yuv.mode}); renderer={self.sdl_yuv.renderer_info}"
                                )
                            t = time.perf_counter()
                            self.sdl_yuv.update(slot[0], slot[1])
                            update_elapsed = time.perf_counter() - t
                            t = time.perf_counter()
                            self.sdl_yuv.present()
                            present_elapsed = time.perf_counter() - t
                            with self.lock:
                                self.texture_update_seconds += update_elapsed
                                self.render_present_seconds += present_elapsed
                                self.imshow_seconds += update_elapsed + present_elapsed
                                self.displayed += 1
                            used_yuv_texture = True

                        if not used_yuv_texture:
                            t = time.perf_counter()
                            preview = self._convert(slot)
                            convert_elapsed = time.perf_counter() - t
                            if self.pygame is None and self.display_backend in ("pygame", "sdl2-yuv-texture"):
                                try:
                                    self._init_display(preview)
                                except Exception as exc:
                                    self.display_backend = "opencv"
                                    print(f"SDL2 accelerated renderer unavailable; using OpenCV fallback: {exc}")
                            t = time.perf_counter()
                            if self.pygame is not None:
                                h, w = preview.shape[:2]
                                self.sdl_surface = self.pygame.image.frombuffer(preview.data, (w, h), "BGR")
                                self.sdl_texture.update(self.sdl_surface)
                                self.sdl_renderer.clear()
                                self.sdl_texture.draw(dstrect=(0, 0, w, h))
                                self.sdl_renderer.present()
                            else:
                                cv2.imshow(self.title, preview)
                            display_elapsed = time.perf_counter() - t
                            with self.lock:
                                self.convert_seconds += convert_elapsed
                                self.imshow_seconds += display_elapsed
                                self.displayed += 1
                    finally:
                        self._release_slot(slot)
                t = time.perf_counter()
                self._pump_display_events()
                key_elapsed = time.perf_counter() - t
                with self.lock:
                    self.key_seconds += key_elapsed
        except BaseException as exc:
            self.error = exc
        finally:
            # If conversion/display failed, return every queued lease so the
            # FFmpeg reader cannot remain blocked waiting for its buffer pool.
            while True:
                try:
                    pending = self.ready.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._release_slot(pending)
                except Exception:
                    pass
            try:
                if self.d3d11_preview is not None:
                    self.d3d11_preview.close()
                    self.d3d11_preview = None
                if self.cuda_converter is not None:
                    try:
                        self.cuda_converter.close()
                    except Exception as cuda_close_exc:
                        # A prior illegal CUDA access can poison the context;
                        # cleanup must not hide the original worker exception.
                        print(f"CUDA preview cleanup warning: {cuda_close_exc}")
                    self.cuda_converter = None
                if self.sdl_yuv is not None:
                    self.sdl_yuv.close()
                    self.sdl_yuv = None
                if self.pygame is not None:
                    # Release SDL objects in reverse creation order on the same
                    # worker thread that owns the window and renderer.
                    try:
                        self.sdl_texture = None
                        self.sdl_renderer = None
                        if self.sdl_window is not None:
                            self.sdl_window.destroy()
                            self.sdl_window = None
                    finally:
                        self.pygame.display.quit()
                elif self.display_backend == "opencv":
                    cv2.destroyWindow(self.title)
            except Exception:
                pass

    def take_key(self) -> int:
        with self.lock:
            key = self.last_key
            self.last_key = -1
            return key

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError("Preview thread did not stop within 10 seconds")
        with self.lock:
            displayed = self.displayed
            submitted = self.submitted
            dropped = self.dropped
            convert = self.convert_seconds
            imshow = self.imshow_seconds
            key = self.key_seconds
        if submitted:
            print("Async preview metrics:")
            print(f"  submitted={submitted}, displayed={displayed}, dropped={dropped}")
            if displayed:
                print(f"  convert={convert*1000/displayed:.3f} ms/displayed frame; "
                      f"render_present={imshow*1000/displayed:.3f} ms/displayed frame; "
                      f"event_pump={key*1000/max(1, self.displayed):.3f} ms/displayed frame (worker loop average); "
                      f"backend={self.display_backend}; renderer={self.sdl_renderer_info}")
                if self.display_backend == "sdl2-yuv-texture":
                    print(f"  texture_update={self.texture_update_seconds*1000/displayed:.3f} ms/frame; "
                          f"render_present={self.render_present_seconds*1000/displayed:.3f} ms/frame; "
                          f"YUV conversion on CPU=0 ms/frame")
                if self.use_cuda and self.cuda_preview_frames:
                    print(f"  CUDA-D3D11 interop: ACTIVE; frames={self.cuda_preview_frames}; "
                          f"submit+present={self.cuda_preview_seconds*1000/self.cuda_preview_frames:.3f} ms/frame; "
                          f"CPU readback=0")
        if self.error is not None:
            raise RuntimeError("Preview worker failed") from self.error


class Generators:
    @staticmethod
    def cv2_input_frames_gen(path: str) -> Iterator[np.ndarray | Area]:
        capture = cv2.VideoCapture(path)
        try:
            if not capture.isOpened():
                raise OSError(f"Cannot open video: {path}")
            yield Area(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            while capture.isOpened():
                ret, frame = capture.read()
                if not ret:
                    break
                yield frame
        finally:
            capture.release()

    @staticmethod
    def cv2_output_frames_gen(
        title: str = "Video Stream",
        preview_scale: float = 0.5,
        preview_every_n: int = 1,
        use_cuda_preview: bool = True,
    ) -> Generator:
        """Submit frames to an independent latest-frame preview worker.

        Main processing never waits for conversion, imshow, or GUI event handling.
        FFmpeg NV12 buffers are transferred by lease to the preview worker.
        This avoids copying full-resolution Y and UV planes for every frame.
        """
        if not 0.0 < preview_scale <= 1.0:
            raise ValueError("preview_scale must be in the range (0.0, 1.0]")
        if preview_every_n < 1:
            raise ValueError("preview_every_n must be >= 1")

        frame_index = 0
        worker = None
        frame = yield None
        try:
            while True:
                should_show = (frame_index % preview_every_n) == 0
                frame_index += 1
                submit_elapsed = 0.0
                if should_show:
                    if worker is None:
                        shape = frame[0].shape if isinstance(frame, tuple) else frame.shape
                        worker = _AsyncPreviewWorker(title, preview_scale, shape, use_cuda_preview)
                    submit_elapsed = worker.submit(frame)
                key = worker.take_key() if worker is not None else -1
                frame = yield (key, submit_elapsed, 0.0, 0.0)
        finally:
            if worker is not None:
                worker.close()

    @staticmethod
    def pynvcodec_nv12_frames_gen(
        path: str,
        queue_size: int = 8,
        gpu_id: int = 0,
    ) -> Iterator[Union[Area, _CudaNV12Frame]]:
        """Decode NVDEC frames directly into CUDA memory; no hwdownload/rawvideo pipe."""
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        try:
            import PyNvVideoCodec as nvc
        except ImportError as exc:
            raise RuntimeError(
                "GPU-resident NV12 decode requires PyNvVideoCodec. Install with: "
                "python -m pip install -U PyNvVideoCodec"
            ) from exc
        if not cuda.is_available():
            raise RuntimeError("PyNvVideoCodec GPU decode requested, but Numba CUDA is unavailable")

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", path],
            check=True, capture_output=True, text=True,
        )
        width, height = map(int, probe.stdout.strip().split("x"))
        if width % 2 or height % 2:
            raise ValueError("NV12 requires even frame width and height")

        decoder = nvc.SimpleDecoder(
            path,
            gpu_id=gpu_id,
            cuda_context=0,
            cuda_stream=0,
            use_device_memory=True,
            decoder_cache_size=max(4, queue_size),
            output_color_type=nvc.OutputColorType.NATIVE,
        )
        try:
            print("Video decode backend: PyNvVideoCodec / NVDEC; output=NV12 CUDA memory; hwdownload=OFF")
            yield Area(height, width)
            while True:
                frames = decoder.get_batch_frames(1)
                if not frames:
                    break
                decoded = frames[0]
                fmt = str(getattr(decoded, "format", "NV12")).upper()
                if "NV12" not in fmt:
                    raise RuntimeError(f"PyNvVideoCodec returned {fmt}, expected native NV12")
                views = decoded.cuda()
                plane_owners = []
                if len(views) >= 2:
                    y_base = cuda.as_cuda_array(views[0])
                    uv_base = cuda.as_cuda_array(views[1])
                    # Retain the exact Numba DeviceNDArray wrappers used to
                    # create the slices below. Keeping only the PyNvVideoCodec
                    # exported views is not sufficient on every CAI adapter
                    # implementation: the Numba wrapper can own the imported
                    # memory handle/lifetime association.
                    plane_owners.extend((y_base, uv_base))
                    # PyNvVideoCodec commonly exposes the single-channel Y
                    # plane as HxWx1 rather than HxW.  Drop only that channel
                    # axis; this is a strided device view and does not copy
                    # pixels back to host memory.
                    if y_base.ndim == 3 and y_base.shape[2] == 1:
                        y_device = y_base[:height, :width, 0]
                    elif y_base.ndim == 2:
                        y_device = y_base[:height, :width]
                    else:
                        raise RuntimeError(
                            f"Unsupported PyNvVideoCodec NV12 Y plane shape: {y_base.shape}; "
                            "expected HxW or HxWx1"
                        )
                    if uv_base.ndim == 2:
                        # Preserve the decoder pitch. reshape() is unsafe here:
                        # NVDEC surfaces commonly have padded row strides.
                        uv_rows = uv_base[:height // 2, :width]
                        uv_view = _CudaArrayInterfaceView(
                            uv_rows, (height // 2, width // 2, 2),
                            (int(uv_rows.strides[0]), 2, 1),
                        )
                        plane_owners.append(uv_view)
                        uv_device = cuda.as_cuda_array(uv_view)
                    elif uv_base.ndim == 1:
                        if uv_base.size < (height // 2) * width:
                            raise RuntimeError("PyNvVideoCodec UV plane is shorter than expected")
                        uv_view = _CudaArrayInterfaceView(
                            uv_base, (height // 2, width // 2, 2), (width, 2, 1)
                        )
                        plane_owners.append(uv_view)
                        uv_device = cuda.as_cuda_array(uv_view)
                    elif uv_base.ndim == 3:
                        uv_device = uv_base[:height // 2, :width // 2, :2]
                    else:
                        raise RuntimeError(f"Unsupported NV12 UV device plane shape: {uv_base.shape}")
                elif len(views) == 1:
                    raw_device = cuda.as_cuda_array(views[0])
                    # Keep the imported Numba wrapper alive for as long as
                    # either derived plane view is used by compositor/preview.
                    plane_owners.append(raw_device)
                    if raw_device.ndim == 2:
                        if raw_device.shape[0] < height + height // 2 or raw_device.shape[1] < width:
                            raise RuntimeError("PyNvVideoCodec returned a combined NV12 plane with an unknown layout")
                        y_device = raw_device[:height, :width]
                        uv_rows = raw_device[height:height + height // 2, :width]
                        uv_view = _CudaArrayInterfaceView(
                            uv_rows, (height // 2, width // 2, 2),
                            (int(uv_rows.strides[0]), 2, 1),
                        )
                        plane_owners.append(uv_view)
                        uv_device = cuda.as_cuda_array(uv_view)
                    elif raw_device.ndim == 1:
                        expected = height * width + (height // 2) * width
                        if raw_device.size < expected:
                            raise RuntimeError("PyNvVideoCodec returned a truncated combined NV12 plane")
                        y_view = _CudaArrayInterfaceView(raw_device, (height, width), (width, 1))
                        uv_view = _CudaArrayInterfaceView(
                            raw_device, (height // 2, width // 2, 2), (width, 2, 1),
                            offset_bytes=height * width,
                        )
                        plane_owners.extend((y_view, uv_view))
                        y_device = cuda.as_cuda_array(y_view)
                        uv_device = cuda.as_cuda_array(uv_view)
                    else:
                        raise RuntimeError(f"Unsupported combined NV12 CUDA shape: {raw_device.shape}")
                else:
                    raise RuntimeError("PyNvVideoCodec did not expose CUDA NV12 planes")
                if y_device.shape != (height, width) or uv_device.shape != (height // 2, width // 2, 2):
                    raise RuntimeError(
                        f"Unexpected NV12 CUDA plane shapes: Y={y_device.shape}, UV={uv_device.shape}; "
                        f"source shapes={[getattr(v, 'shape', None) for v in views]}"
                    )
                if y_device.dtype != np.uint8 or uv_device.dtype != np.uint8:
                    raise RuntimeError(f"Expected uint8 NV12, got Y={y_device.dtype}, UV={uv_device.dtype}")
                # Keep the DecodedFrame object and any strided CAI adapters alive
                # until composite/preview consumers release this wrapper.
                yield _CudaNV12Frame(
                    y_device, uv_device, decoded, plane_owners, source_views=views
                )
        finally:
            del decoder

    @staticmethod
    def ffmpeg_nv12_frames_gen(
        path: str,
        ffmpeg: str = "ffmpeg",
        queue_size: int = 3,
    ) -> Iterator[Union[Area, Tuple[np.ndarray, np.ndarray]]]:
        """
        Decode with NVDEC and download NV12 frames.

        A background reader thread continuously drains FFmpeg stdout into a
        bounded pool of reusable bytearrays. The consumer returns a buffer to
        the pool only when it requests the next frame, so the yielded NumPy
        views remain valid while the current frame is being composited/displayed.
        """
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")

        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=s=x:p=0", path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        width, height = map(int, probe.stdout.strip().split("x"))
        if width % 2 or height % 2:
            raise ValueError("NV12 requires even frame width and height")

        frame_bytes = width * height * 3 // 2
        y_bytes = width * height
        proc = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                "-i", path, "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", "hwdownload,format=nv12",
                "-pix_fmt", "nv12", "-fps_mode", "passthrough",
                "-f", "rawvideo", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=frame_bytes,
        )

        # One buffer may be held by the consumer while queue_size buffers
        # are waiting to be consumed, plus one spare for smooth producer work.
        buffer_count = queue_size + 2
        free_buffers = queue.Queue(maxsize=buffer_count)
        ready_frames = queue.Queue(maxsize=queue_size)
        for _ in range(buffer_count):
            free_buffers.put(bytearray(frame_bytes))

        stop_event = threading.Event()
        sentinel = object()

        def put_with_stop(q, item):
            while not stop_event.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def reader_worker():
            try:
                while not stop_event.is_set():
                    try:
                        raw = free_buffers.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    view = memoryview(raw)
                    offset = 0
                    while offset < frame_bytes and not stop_event.is_set():
                        received = proc.stdout.readinto(view[offset:])
                        if not received:
                            break
                        offset += received

                    if offset == 0:
                        free_buffers.put(raw)
                        code = proc.poll()
                        if code not in (None, 0):
                            put_with_stop(ready_frames, RuntimeError(
                                f"FFmpeg exited with code {code}; check CUDA/NVDEC support and input path"
                            ))
                        else:
                            put_with_stop(ready_frames, sentinel)
                        return

                    if offset != frame_bytes:
                        free_buffers.put(raw)
                        put_with_stop(
                            ready_frames,
                            RuntimeError(f"Truncated NV12 frame: {offset}/{frame_bytes} bytes"),
                        )
                        return

                    if not put_with_stop(ready_frames, raw):
                        free_buffers.put(raw)
                        return
            except BaseException as exc:
                put_with_stop(ready_frames, exc)

        worker = None
        try:
            yield Area(height, width)
            worker = threading.Thread(
                target=reader_worker,
                name="ffmpeg-nv12-reader",
                daemon=True,
            )
            worker.start()

            previous_frame = None
            while True:
                # A frame not transferred to preview remains consumer-owned and
                # is recycled when the consumer requests the next frame. A
                # transferred frame is recycled by the preview worker on release.
                if previous_frame is not None:
                    if not previous_frame._transferred:
                        previous_frame.release()
                    previous_frame = None

                item = ready_frames.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item

                raw = item
                packed = np.frombuffer(raw, dtype=np.uint8)
                y_plane = packed[:y_bytes].reshape(height, width)
                uv_plane = packed[y_bytes:].reshape(height // 2, width // 2, 2)
                frame = _NV12Frame(y_plane, uv_plane, raw, free_buffers.put)
                previous_frame = frame
                yield frame

            code = proc.wait()
            if code:
                raise RuntimeError(
                    f"FFmpeg exited with code {code}; check CUDA/NVDEC support and input path"
                )
        finally:
            if 'previous_frame' in locals() and previous_frame is not None and not previous_frame._transferred:
                previous_frame.release()
            stop_event.set()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if worker is not None:
                worker.join(timeout=2)
            if proc.stdout:
                proc.stdout.close()

    @staticmethod
    def diagonal_moving_gen(start_before: Point, step_lim: Tuple[int, int]) -> Iterator[Tuple[int, int]]:
        x = Convertors.randint((0, start_before.x))
        y = Convertors.randint((0, start_before.y))
        while True:
            step = Convertors.randint(step_lim)
            x += step
            y += step
            if x < 0:
                x = 0
            if y < 0:
                y = 0
            yield (x, y)

    @staticmethod
    def random_moving_gen(start_before: Point, x_step_lim: Tuple[int, int], y_step_lim: Tuple[int, int]) -> Iterator[Tuple[int, int]]:
        x = Convertors.randint((0, start_before.x))
        y = Convertors.randint((0, start_before.y))
        while True:
            x += Convertors.randint(x_step_lim)
            y += Convertors.randint(y_step_lim)
            if x < 0:
                x = 0
            if y < 0:
                y = 0
            yield (x, y)


@njit(cache=True, nogil=True, parallel=True)
def _blend_sparse_bgra(frame: np.ndarray, overlay: np.ndarray, xs: np.ndarray, ys: np.ndarray, x: int, y: int) -> None:
    frame_h, frame_w = frame.shape[:2]
    for i in prange(xs.size):
        ox = xs[i]
        oy = ys[i]
        px = x + ox
        py = y + oy
        if px < 0 or py < 0 or px >= frame_w or py >= frame_h:
            continue
        alpha = int(overlay[oy, ox, 3])
        if alpha == 255:
            frame[py, px, 0] = overlay[oy, ox, 0]
            frame[py, px, 1] = overlay[oy, ox, 1]
            frame[py, px, 2] = overlay[oy, ox, 2]
            continue
        inv_alpha = 255 - alpha
        for c in range(3):
            foreground = int(overlay[oy, ox, c])
            background = int(frame[py, px, c])
            frame[py, px, c] = (foreground * alpha + background * inv_alpha + 127) // 255


@njit(cache=True, nogil=True, parallel=True)
def _blend_fused_nv12(
    y_plane: np.ndarray,
    uv_plane: np.ndarray,
    active_x: np.ndarray,
    active_y: np.ndarray,
    active_alpha: np.ndarray,
    active_y_premul: np.ndarray,
    active_blocks: np.ndarray,
    active_block_offsets: np.ndarray,
    active_uv_alpha: np.ndarray,
    active_uv_cb_premul: np.ndarray,
    active_uv_cr_premul: np.ndarray,
    x: int,
    y: int,
) -> None:
    """Blend sparse precomputed overlay data into NV12 planes.

    Luma pixels and UV blocks are independently writable, so each loop can be
    parallelized without races. UV block sums were calculated once per overlay
    and origin parity, not rebuilt by scanning 2x2 pixels on every video frame.
    """
    frame_h, frame_w = y_plane.shape
    inv_255 = 1.0 / 255.0

    # Luma: each active overlay pixel maps to one unique destination pixel.
    for i in prange(active_x.size):
        px = x + active_x[i]
        py = y + active_y[i]
        if 0 <= px < frame_w and 0 <= py < frame_h:
            alpha = int(active_alpha[i])
            old_y = int(y_plane[py, px])
            y_plane[py, px] = int(
                (active_y_premul[i] + old_y * (255 - alpha) + 127.0) * inv_255
            )

    # Chroma: one update per occupied 2x2 UV sample. The parity-specific list
    # handles odd/even overlay positions, including negative positions.
    parity_index = (y & 1) * 2 + (x & 1)
    start = active_block_offsets[parity_index]
    end = active_block_offsets[parity_index + 1]
    base_bx = x // 2
    base_by = y // 2
    uv_h, uv_w = uv_plane.shape[:2]

    for i in prange(start, end):
        bx = base_bx + active_blocks[i, 0]
        by = base_by + active_blocks[i, 1]
        if 0 <= bx < uv_w and 0 <= by < uv_h:
            alpha_sum = int(active_uv_alpha[i])
            old_cb = float(uv_plane[by, bx, 0])
            old_cr = float(uv_plane[by, bx, 1])
            alpha_quarter = alpha_sum * 0.25
            inv_alpha = 255.0 - alpha_quarter
            uv_plane[by, bx, 0] = int(
                (active_uv_cb_premul[i] * 0.25 + old_cb * inv_alpha + 127.0) * inv_255
            )
            uv_plane[by, bx, 1] = int(
                (active_uv_cr_premul[i] * 0.25 + old_cr * inv_alpha + 127.0) * inv_255
            )


class VideoEngine:

    def __init__(self, input_frames_gen: Iterator, output_frames_gen: Generator,
                 storage: OverlayersStorage, move_step_lim: Tuple[float, float] = (0.01, 0.01),
                 use_cuda_compositor: bool = True):
        self._input_frames_gen = input_frames_gen
        self._output_frames_gen = output_frames_gen
        self._storage: OverlayersStorage = storage
        self._overlayers: List[VideoEngineOverlayer] = []
        self._resolution: Area = next(self._input_frames_gen)
        self._move_step_lim: Tuple[float, float] = move_step_lim
        self._next_rotate_frame: int = 0
        self._started_at: float = 0.0
        self._rendered_frames = 0
        self._stage_seconds = {"input": 0.0, "composite": 0.0, "preview_submit": 0.0}
        # These are diagnostic sub-stages included inside "composite", not additive stages.
        self._gpu_transfer_seconds = {"upload": 0.0, "kernel": 0.0, "readback": 0.0}
        self._use_cuda_compositor = use_cuda_compositor
        self._cuda_compositor = None
        self._warmup_numba_kernels()

    def _warmup_numba_kernels(self) -> None:
        """Compile JIT kernels before FPS measurements start."""
        if len(self._storage) == 0:
            return
        op = self._storage.get_next_params_list(1)[0]
        empty_i32 = op.active_x[:0]
        empty_u8 = op.active_alpha[:0]
        empty_f32 = op.active_y_premul[:0]
        empty_blocks = op.active_blocks[:0]
        empty_u16 = op.active_uv_alpha[:0]
        empty_f64_cb = op.active_uv_cb_premul[:0]
        empty_f64_cr = op.active_uv_cr_premul[:0]
        dummy_y = np.zeros((2, 2), dtype=np.uint8)
        dummy_uv = np.zeros((1, 1, 2), dtype=np.uint8)
        _blend_fused_nv12(
            dummy_y, dummy_uv,
            empty_i32, empty_i32, empty_u8, empty_f32,
            empty_blocks, op.active_block_offsets,
            empty_u16, empty_f64_cb, empty_f64_cr,
            0, 0,
        )
        # Also compile the OpenCV-camera/BGR path so its first frame is not
        # charged with JIT compilation time either.
        _blend_sparse_bgra(
            np.zeros((2, 2, 3), dtype=np.uint8), op.bgra[:1, :1],
            empty_i32, empty_i32, 0, 0,
        )

    def _print_stage_metrics(self) -> None:
        frames = self._rendered_frames
        if not frames:
            return
        measured = sum(self._stage_seconds.values())
        total = self.elapsed_seconds
        other = max(0.0, total - measured)
        print("VideoEngine stage averages (ms/frame):")
        for name, seconds in self._stage_seconds.items():
            average_ms = seconds * 1000.0 / frames
            share = (seconds / total * 100.0) if total else 0.0
            print(f"  {name:>9}: {average_ms:7.3f} ms  ({share:5.1f}% of runtime)")
        print(f"  {'other':>9}: {other * 1000.0 / frames:7.3f} ms  ({other / total * 100.0 if total else 0.0:5.1f}% of runtime; rotation/Python overhead)")
        gpu_detail_total = sum(self._gpu_transfer_seconds.values())
        if gpu_detail_total > 0:
            print("CUDA compositor sub-stages (included in composite; not additive):")
            for name, seconds in self._gpu_transfer_seconds.items():
                print(f"  {name:>9}: {seconds * 1000.0 / frames:7.3f} ms/frame")

    def _rotate_overlayers(self, count: int) -> None:
        new_overlayers: List[OverlayParams] = self._storage.get_next_params_list(count)
        move_step_scaler: float = Convertors.randfloat(self._move_step_lim, 4)
        step: Point = Point(int(self._resolution.width * move_step_scaler), int(self._resolution.height * move_step_scaler))
        self._overlayers: List[VideoEngineOverlayer] = [VideoEngineOverlayer(spl, Generators.random_moving_gen(Point(self._resolution.width//2, self._resolution.height//2), (-step.x, step.x), (-step.y, step.y))) for spl in new_overlayers]

    @classmethod
    def _frame_apply_overlay(cls, frame, overlayer: VideoEngineOverlayer):
        point = next(overlayer.moving_gen)
        op = overlayer.params
        if isinstance(frame, tuple):
            _blend_fused_nv12(
                frame[0], frame[1],
                op.active_x, op.active_y, op.active_alpha, op.active_y_premul,
                op.active_blocks, op.active_block_offsets,
                op.active_uv_alpha, op.active_uv_cb_premul, op.active_uv_cr_premul,
                point[0], point[1],
            )
        else:
            _blend_sparse_bgra(frame, op.bgra, op.active_x, op.active_y, point[0], point[1])
        return frame

    def _composite_frame(self, frame):
        layers = [(over.params, *next(over.moving_gen)) for over in self._overlayers]
        if isinstance(frame, _CudaNV12Frame):
            if not self._use_cuda_compositor:
                raise RuntimeError("GPU-resident NV12 frame requires the CUDA compositor")
            if self._cuda_compositor is None:
                self._cuda_compositor = _CudaNV12Compositor()
            self._cuda_compositor.apply_device(frame.y_device, frame.uv_device, layers)
            # apply_device synchronizes the compositor stream before returning.
            # Carry that fact with the leased NVDEC surface to the async presenter.
            frame._cuda_ready = True
            self._gpu_transfer_seconds["upload"] += self._cuda_compositor.last_upload_seconds
            self._gpu_transfer_seconds["kernel"] += self._cuda_compositor.last_kernel_seconds
            self._gpu_transfer_seconds["readback"] += self._cuda_compositor.last_download_seconds
            return frame
        if isinstance(frame, tuple):
            if self._use_cuda_compositor:
                if self._cuda_compositor is None:
                    self._cuda_compositor = _CudaNV12Compositor()
                self._cuda_compositor.apply_host(frame[0], frame[1], layers)
                self._gpu_transfer_seconds["upload"] += self._cuda_compositor.last_upload_seconds
                self._gpu_transfer_seconds["kernel"] += self._cuda_compositor.last_kernel_seconds
                self._gpu_transfer_seconds["readback"] += self._cuda_compositor.last_download_seconds
                return frame
            for over, (op, x, y) in zip(self._overlayers, layers):
                _blend_fused_nv12(
                    frame[0], frame[1], op.active_x, op.active_y, op.active_alpha,
                    op.active_y_premul, op.active_blocks, op.active_block_offsets,
                    op.active_uv_alpha, op.active_uv_cb_premul, op.active_uv_cr_premul,
                    x, y,
                )
            return frame
        for over, (op, x, y) in zip(self._overlayers, layers):
            _blend_sparse_bgra(frame, op.bgra, op.active_x, op.active_y, x, y)
        return frame

    def start_with_metrics(self, rotation_lim: Tuple[int, int] = (480, 480), overlayers_count_lim: Tuple[int, int] = (1, 4), stop_at: int = -1) -> None:
        next(self._output_frames_gen)
        print(f"Starting VideoEngine with input frames resolution: {self._resolution}")
        self._started_at = time.perf_counter()
        iterator = iter(self._input_frames_gen)
        while True:
            if self._rendered_frames == stop_at:
                break
            stage_m = time.perf_counter()
            try:
                frame = next(iterator)
            except StopIteration:
                break
            self._stage_seconds["input"] += time.perf_counter() - stage_m

            if self._rendered_frames == self._next_rotate_frame:
                self._next_rotate_frame += Convertors.randint(rotation_lim)
                self._rotate_overlayers(Convertors.randint(overlayers_count_lim))
                print(f"    --  Overlayers rotated, current overlayers count: {len(self._overlayers)}, next rotation frame no: {self._next_rotate_frame}  --    ")

            frame_m = time.perf_counter()

            frame = self._composite_frame(frame)

            composite_elapsed = time.perf_counter() - frame_m
            self._stage_seconds["composite"] += composite_elapsed

            key, convert_s, imshow_s, waitkey_s = self._output_frames_gen.send(frame)
            self._stage_seconds["preview_submit"] += convert_s
            self._rendered_frames += 1
            if key == ord('q'):
                self._print_stage_metrics()
                self.stop()

        self._print_stage_metrics()

    def start(self, rotation_lim: Tuple[int, int] = (480, 480), overlayers_count_lim: Tuple[int, int] = (1, 4)) -> None:
        next(self._output_frames_gen)
        self._started_at = time.perf_counter()
        iterator = iter(self._input_frames_gen)
        while True:
            stage_m = time.perf_counter()
            try:
                frame = next(iterator)
            except StopIteration:
                break
            self._stage_seconds["input"] += time.perf_counter() - stage_m

            if self._rendered_frames == self._next_rotate_frame:
                self._next_rotate_frame += Convertors.randint(rotation_lim)
                self._rotate_overlayers(Convertors.randint(overlayers_count_lim))

            stage_m = time.perf_counter()
            frame = self._composite_frame(frame)
            self._stage_seconds["composite"] += time.perf_counter() - stage_m

            key, convert_s, imshow_s, waitkey_s = self._output_frames_gen.send(frame)
            self._stage_seconds["preview_submit"] += convert_s
            self._rendered_frames += 1
            if key == ord('q'):
                self._print_stage_metrics()
                self.stop()

        self._print_stage_metrics()

    def start_decode_only(self):
        next(self._output_frames_gen)
        self._started_at = time.perf_counter()
        iterator = iter(self._input_frames_gen)
        while True:
            stage_m = time.perf_counter()
            try:
                frame = next(iterator)
            except StopIteration:
                break
            self._stage_seconds["input"] += time.perf_counter() - stage_m

            key, convert_s, imshow_s, waitkey_s = self._output_frames_gen.send(frame)
            self._stage_seconds["preview_submit"] += convert_s
            self._rendered_frames += 1
            if key == ord('q'):
                self._print_stage_metrics()
                self.stop()

        self._print_stage_metrics()

    @property
    def rendered_frames(self) -> int:
        return self._rendered_frames

    @property
    def elapsed_seconds(self) -> float:
        if not self._started_at:
            return 0.0
        return TimeMetrics.elapsed_from(self._started_at)

    def stop(self) -> None:
        raise InterruptedError()

    def release_resources(self) -> None:
        # Stop and join the preview worker BEFORE destroying the NVDEC decoder.
        # The worker may still hold a _CudaNV12Frame backed by a decoder surface.
        # Closing the input generator first can tear down the decoder while that
        # surface is still being consumed by the preview thread.
        first_error = None
        for generator in (self._output_frames_gen, self._input_frames_gen):
            try:
                generator.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.release_resources()
        return False

    @staticmethod
    def get_ready_cameras(attempts: int = 5) -> List[CameraInfo]:
        result = list()
        for cam in enumerate_cameras():
            try:
                cap = cv2.VideoCapture(cam.index, cam.backend)
                if not cap.isOpened():
                    continue
                for _ in range(attempts):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        height, width = frame.shape[:2]
                        result.append(CameraInfo(cam.index, cam.backend, cam.name, cam.vid, cam.pid, Area(height, width)))
                        break
            finally:
                cap.release()
        return result


def initialize_storage(font_size: Tuple[int, int], storage_length: int = 12, code_dir: str = None) -> Optional[OverlayersStorage]:
    started_at = TimeMetrics.new()
    storage = OverlayersStorage(code_dir, storage_length=storage_length) if code_dir else OverlayersStorage("./data/test/code_written/", storage_length=storage_length)
    storage.generate_code_imgs(frame_data=font_size)
    if bytes_count := storage.overlayers_params_byte_size():
        print(
            f"Initializated OverlayersStorage(len={storage.max_storage_length()}) => {storage.chunks_symbols_count()} symbols in chunks, {bytes_count} bytes({Convertors.bytes_to_mb(bytes_count)} Mbytes), overlayers params generated at {TimeMetrics.elapsed_from(started_at)} secs!")
    else:
        print(f"OverlayersStorage initialization failed, aborting!")
        return None
    return storage


def main(video_path: Union[str, int], mode: Literal["metrics","simple","decode","debug"], storage: OverlayersStorage,
         preview_scale: float = 0.5, preview_every_n: int = 1, decode_queue_size: int = 8,
         stop_at: int = -1, decode_backend: Literal["pynvvideocodec", "ffmpeg_host"] = "pynvvideocodec",
         gpu_id: int = 0, use_cuda_compositor: bool = True, window_title: str = "Pipeline output",
         overlayers_count_lim: Tuple[int,int] = (4,4)) -> int:
    ve = None
    try:
        # Tune the cap (e.g. 4, 8, 12) against the target CPU. Numba's configured
        # maximum is respected, so NUMBA_NUM_THREADS can still be used externally.
        set_num_threads(min(NUMBA_MAX_THREADS, get_num_threads()))
        print(f"Numba worker threads: {get_num_threads()}")
        # File input defaults to NVDEC surfaces that remain in CUDA memory.
        # ffmpeg_host is retained only as an explicit compatibility/benchmark path.
        if isinstance(video_path, int):
            input_gen = Generators.cv2_input_frames_gen(video_path)
        elif decode_backend == "pynvvideocodec":
            input_gen = Generators.pynvcodec_nv12_frames_gen(
                str(video_path), queue_size=decode_queue_size, gpu_id=gpu_id
            )
        elif decode_backend == "ffmpeg_host":
            input_gen = Generators.ffmpeg_nv12_frames_gen(
                str(video_path), queue_size=decode_queue_size
            )
            print("WARNING: decode_backend=ffmpeg_host uses hwdownload and host NV12 buffers")
        else:
            raise ValueError(f"Unknown decode_backend: {decode_backend}")
        output_gen = Generators.cv2_output_frames_gen(
            window_title, preview_scale=preview_scale,
            preview_every_n=preview_every_n, use_cuda_preview=True,
        )
        ve = VideoEngine(input_gen, output_gen, storage, use_cuda_compositor=use_cuda_compositor)
        with ve:
            match mode:
                case "debug":
                    random.seed(42)
                    ve.start_with_metrics(rotation_lim=(1080, 1080), overlayers_count_lim=overlayers_count_lim, stop_at=stop_at)
                case "metrics":
                    ve.start_with_metrics(rotation_lim=(240, 1080), stop_at=stop_at)
                case "simple":
                    ve.start(rotation_lim=(240, 1080))
                case "decode":
                    ve.start_decode_only()
                case _:
                    print(F"Unknown mode: {mode}, aborting!")
    except GeneratorExit:
        print(f"VideoEngine stopped!")
    except KeyboardInterrupt:
        print(f"VideoEngine keyboard interrupted!")
    except InterruptedError:
        print(f"VideoEngine interrupted by user!")
    except OSError as ose:
        print(f"VideoEngine OSError: {ose}")
    else:
        return 0
    finally:
        if ve is not None:
            seconds = ve.elapsed_seconds
            frames = ve.rendered_frames
            if seconds > 0 and frames > 0:
                print(f"VideoEngine metrics: rendered {frames} frames at {seconds} secs({TimeMetricsColorizer.colorize_fps(round(frames / seconds, 5))} frame/sec) => overall {TimeMetricsColorizer.colorize_full_frame(round(seconds / frames, 5))} sec/frame!")
    return -1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Overlay pipeline with CUDA compositor and GPU-resident NVDEC input.\nWARNING THIS ENDPOINT IS RELEVANT!")
    parser.add_argument("-c", "--camera", type=str, default=None, help="Use camera with name")
    parser.add_argument("-v", "--video", type=str, default=None, help="Path to video file")
    parser.add_argument("-d", "--debug", action=argparse.BooleanOptionalAction, default=True, help="Run the performance test sequence")
    parser.add_argument("-a", "--attempts", type=int, default=5, help="Main test runs count")
    parser.add_argument("--overlayers", type=int, default=8)
    parser.add_argument("--preview_scale", type=float, default=1)
    parser.add_argument("--preview_every_n", type=int, default=1)
    parser.add_argument("--decode_queue_size", type=int, default=8)
    parser.add_argument("--stop_at", type=int, default=1920)
    parser.add_argument("--decode_backend", choices=("pynvvideocodec", "ffmpeg_host"), default="pynvvideocodec")
    parser.add_argument("--gpu_id", type=int, default=0, help="CUDA/NVDEC GPU ordinal")
    parser.add_argument("--use_cuda_compositor", action=argparse.BooleanOptionalAction, default=True)

    # Locations
    current_script_dir: Path = Convertors.current_script_dir()
    root_dir: Path = Convertors.root_dir()
    code_dir: str = str(root_dir / "data" / "test" / "code_written")
    videos_dir: str = str(root_dir / "data" / "test" / "videos")
    _FHD_60 = f"{videos_dir}/FHD_60.mp4"
    _4K_30 = f"{videos_dir}/4K_30.mp4"
    _4K_60 = f"{videos_dir}/4K_60.mp4"

    cashed_storage = initialize_storage(font_size=(12, 16), code_dir=code_dir)
    args = parser.parse_args()
    print(f"Overlayers: {args.overlayers}, preview scale: {args.preview_scale}, Preview Every N Frames: {args.preview_every_n} 4K 60FPS, stop_at {args.stop_at} frame, {args.attempts}")
    print(f"Debug test only: {args.debug}, Camera: {args.camera}")
    if args.debug:
        run_test_seq(lambda: main(_4K_60, mode="debug", preview_scale=args.preview_scale, preview_every_n=args.preview_every_n, decode_queue_size=args.decode_queue_size, stop_at=args.stop_at, storage=cashed_storage,
                                  decode_backend=args.decode_backend, gpu_id=args.gpu_id, use_cuda_compositor=args.use_cuda_compositor, overlayers_count_lim=(args.overlayers, args.overlayers)), args.attempts)
        sys.exit(
            main(_4K_60, mode="debug", preview_scale=args.preview_scale, preview_every_n=999999, decode_queue_size=args.decode_queue_size, stop_at=args.stop_at, storage=cashed_storage, decode_backend=args.decode_backend, gpu_id=args.gpu_id,
                 overlayers_count_lim=(args.overlayers, args.overlayers), use_cuda_compositor=args.use_cuda_compositor))
    if args.camera is not None:
        for camera in VideoEngine.get_ready_cameras():
            if args.camera in camera.name:
                print(f"Trying use camera: {camera}")
                sys.exit(main(camera.index, mode="debug", preview_scale=args.preview_scale, preview_every_n=args.preview_every_n, decode_queue_size=args.decode_queue_size, stop_at=args.stop_at, storage=cashed_storage,
                              decode_backend=args.decode_backend, gpu_id=args.gpu_id, overlayers_count_lim=(args.overlayers, args.overlayers), use_cuda_compositor=args.use_cuda_compositor))
    if args.video is not None:
        if os.path.exists(args.video):
            sys.exit(main(args.video, mode="debug", preview_scale=args.preview_scale, preview_every_n=args.preview_every_n, decode_queue_size=args.decode_queue_size, stop_at=args.stop_at, storage=cashed_storage,
                          decode_backend=args.decode_backend, gpu_id=args.gpu_id, overlayers_count_lim=(args.overlayers, args.overlayers), use_cuda_compositor=args.use_cuda_compositor))
        else:
            print(f"Video file not found: {args.video}")
