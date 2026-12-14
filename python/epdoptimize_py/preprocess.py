from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Sequence, Tuple, Union

from PIL import Image, ImageColor, ImageEnhance, ImageFilter, ImageOps

DEFAULT_WIDTH = 720
DEFAULT_HEIGHT = 480
MAX_DIMENSION = 8192
MAX_PIXELS = 16_777_216


class FitMode(str, Enum):
    COVER = "cover"
    CONTAIN = "contain"
    BLUR_PAD = "blur_pad"
    STRETCH = "stretch"
    CROP_ONLY = "crop_only"
    FIT_INSIDE = "fit_inside"


_FIT_ALIASES: dict[str, FitMode] = {
    "cover": FitMode.COVER,
    "crop": FitMode.COVER,
    "fill_crop": FitMode.COVER,
    "contain": FitMode.CONTAIN,
    "pad": FitMode.CONTAIN,
    "letterbox": FitMode.CONTAIN,
    "blur_pad": FitMode.BLUR_PAD,
    "blur-pad": FitMode.BLUR_PAD,
    "blur": FitMode.BLUR_PAD,
    "blurpad": FitMode.BLUR_PAD,
    "stretch": FitMode.STRETCH,
    "fill": FitMode.STRETCH,
    "distort": FitMode.STRETCH,
    "crop_only": FitMode.CROP_ONLY,
    "crop-only": FitMode.CROP_ONLY,
    "center_crop": FitMode.CROP_ONLY,
    "none": FitMode.CROP_ONLY,
    "fit_inside": FitMode.FIT_INSIDE,
    "fit-inside": FitMode.FIT_INSIDE,
    "scale_inside": FitMode.FIT_INSIDE,
    "keep_aspect": FitMode.FIT_INSIDE,
}

_ANCHOR_MAP: dict[str, tuple[float, float]] = {
    "center": (0.5, 0.5),
    "top": (0.5, 0.0),
    "bottom": (0.5, 1.0),
    "left": (0.0, 0.5),
    "right": (1.0, 0.5),
    "top-left": (0.0, 0.0),
    "top_left": (0.0, 0.0),
    "topleft": (0.0, 0.0),
    "top-right": (1.0, 0.0),
    "top_right": (1.0, 0.0),
    "topright": (1.0, 0.0),
    "bottom-left": (0.0, 1.0),
    "bottom_left": (0.0, 1.0),
    "bottomleft": (0.0, 1.0),
    "bottom-right": (1.0, 1.0),
    "bottom_right": (1.0, 1.0),
    "bottomright": (1.0, 1.0),
}

_RESAMPLE_MAP: dict[str, Image.Resampling] = {
    "lanczos": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "nearest": Image.Resampling.NEAREST,
    "box": Image.Resampling.BOX,
    "hamming": Image.Resampling.HAMMING,
}

AnchorInput = Union[str, Tuple[float, float]]
ColorInput = Union[str, Tuple[int, int, int], Sequence[int]]
AutoRotateInput = Union[bool, str, None]
SizeInput = Union[str, Tuple[int, int]]


@dataclass(frozen=True)
class PreprocessOptions:
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    fit: FitMode | str = FitMode.COVER
    anchor: AnchorInput = "center"
    pad_color: ColorInput = "#FFFFFF"
    blur_radius: float = 24.0
    blur_brightness: float = 0.85
    auto_rotate: AutoRotateInput = "none"
    rotate: int = 0
    exif_transpose: bool = True
    resample: str = "lanczos"
    allow_upscale: bool = True


def parse_size(
    size: SizeInput | None = None,
    width: int | None = None,
    height: int | None = None,
) -> tuple[int, int]:
    if size is not None:
        if isinstance(size, str):
            match = re.fullmatch(r"\s*(\d+)\s*[xX×,]\s*(\d+)\s*", size)
            if not match:
                raise ValueError(
                    f"Invalid size string {size!r}. Expected format like '720x480'."
                )
            w, h = int(match.group(1)), int(match.group(2))
        elif (
            isinstance(size, (tuple, list))
            and len(size) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in size)
        ):
            w, h = int(size[0]), int(size[1])
        else:
            raise ValueError(
                f"Invalid size {size!r}. Expected 'WxH' string or (width, height) tuple."
            )
    else:
        w = DEFAULT_WIDTH if width is None else width
        h = DEFAULT_HEIGHT if height is None else height

    if (
        not isinstance(w, int)
        or not isinstance(h, int)
        or isinstance(w, bool)
        or isinstance(h, bool)
        or w < 1
        or h < 1
        or w > MAX_DIMENSION
        or h > MAX_DIMENSION
    ):
        raise ValueError(
            f"Resolution dimensions must be integers in 1..{MAX_DIMENSION}, got {w}x{h}."
        )
    if w * h > MAX_PIXELS:
        raise ValueError(
            f"Resolution {w}x{h} exceeds maximum allowed {MAX_PIXELS} pixels (16 MP)."
        )
    return w, h


def parse_fit_mode(fit: FitMode | str) -> FitMode:
    if isinstance(fit, FitMode):
        return fit
    if isinstance(fit, str):
        key = fit.strip().lower()
        if key in _FIT_ALIASES:
            return _FIT_ALIASES[key]
    valid = ", ".join(m.value for m in FitMode)
    raise ValueError(f"Unsupported fit mode {fit!r}. Supported modes: {valid}")


def parse_anchor(anchor: AnchorInput) -> tuple[float, float]:
    if isinstance(anchor, str):
        key = anchor.strip().lower()
        if key in _ANCHOR_MAP:
            return _ANCHOR_MAP[key]
        parts = re.split(r"[,:\s]+", key)
        if len(parts) == 2:
            try:
                ax, ay = float(parts[0]), float(parts[1])
                return _validate_anchor_tuple((ax, ay))
            except ValueError:
                pass
        valid = ", ".join(sorted({"center", "top", "bottom", "left", "right", "top-left", "top-right", "bottom-left", "bottom-right"}))
        raise ValueError(
            f"Invalid anchor {anchor!r}. Use one of ({valid}) or 'x,y' in 0..1."
        )
    if isinstance(anchor, (tuple, list)) and len(anchor) == 2:
        return _validate_anchor_tuple((float(anchor[0]), float(anchor[1])))
    raise ValueError(f"Invalid anchor {anchor!r}.")


def _validate_anchor_tuple(pair: tuple[float, float]) -> tuple[float, float]:
    ax, ay = pair
    if not (0.0 <= ax <= 1.0 and 0.0 <= ay <= 1.0):
        raise ValueError(f"Anchor coordinates must be within [0.0, 1.0], got {pair}.")
    return ax, ay


def parse_resample(resample: str) -> Image.Resampling:
    key = resample.strip().lower()
    if key in _RESAMPLE_MAP:
        return _RESAMPLE_MAP[key]
    valid = ", ".join(_RESAMPLE_MAP.keys())
    raise ValueError(f"Unsupported resample filter {resample!r}. Valid: {valid}")


def _parse_auto_rotate(auto_rotate: AutoRotateInput) -> str:
    if auto_rotate is None or auto_rotate is False:
        return "none"
    if auto_rotate is True:
        return "cw"
    if isinstance(auto_rotate, str):
        key = auto_rotate.strip().lower()
        if key in ("none", "off", "false", "0"):
            return "none"
        if key in ("cw", "auto", "true", "best", "90", "clockwise"):
            return "cw"
        if key in ("ccw", "-90", "270", "counterclockwise"):
            return "ccw"
    raise ValueError(
        f"Invalid auto_rotate {auto_rotate!r}. Expected 'none', 'cw', 'ccw', or bool."
    )


def _sample_edge_color(image: Image.Image) -> tuple[int, int, int]:
    rgb = image.convert("RGB")
    w, h = rgb.size
    px = rgb.load()
    r_sum = g_sum = b_sum = count = 0

    for x in range(w):
        for y in (0, h - 1):
            r, g, b = px[x, y]
            r_sum += r
            g_sum += g
            b_sum += b
            count += 1
    for y in range(1, h - 1):
        for x in (0, w - 1):
            r, g, b = px[x, y]
            r_sum += r
            g_sum += g
            b_sum += b
            count += 1

    if count == 0:
        return (255, 255, 255)
    return (
        int(round(r_sum / count)),
        int(round(g_sum / count)),
        int(round(b_sum / count)),
    )


def resolve_pad_color(
    pad_color: ColorInput,
    source_image: Image.Image | None = None,
) -> tuple[int, int, int]:
    if isinstance(pad_color, str):
        cleaned = pad_color.strip().lower()
        if cleaned == "auto":
            if source_image is None:
                return (255, 255, 255)
            return _sample_edge_color(source_image)
        rgb = ImageColor.getrgb(pad_color.strip())
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]))

    if isinstance(pad_color, Sequence) and len(pad_color) >= 3:
        r, g, b = int(pad_color[0]), int(pad_color[1]), int(pad_color[2])
        if all(0 <= c <= 255 for c in (r, g, b)):
            return (r, g, b)
    raise ValueError(
        f"Invalid pad_color {pad_color!r}. Use a CSS/hex color, 'auto', or (R, G, B)."
    )


def _flatten_alpha(image: Image.Image, bg_rgb: tuple[int, int, int]) -> Image.Image:
    has_alpha = image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if not has_alpha:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def _apply_rotations(
    image: Image.Image,
    target_w: int,
    target_h: int,
    rotate: int,
    auto_rotate: str,
) -> Image.Image:
    if rotate not in (0, 90, 180, 270):
        raise ValueError(f"rotate must be one of 0, 90, 180, 270; got {rotate}.")

    # Pillow ROTATE_* constants are counter-clockwise (ROTATE_270 == 90 deg CW).
    result = image
    if rotate == 90:
        result = result.transpose(Image.Transpose.ROTATE_270)
    elif rotate == 180:
        result = result.transpose(Image.Transpose.ROTATE_180)
    elif rotate == 270:
        result = result.transpose(Image.Transpose.ROTATE_90)

    if auto_rotate != "none" and target_w != target_h:
        src_w, src_h = result.size
        src_is_landscape = src_w > src_h
        dst_is_landscape = target_w > target_h
        if src_w != src_h and src_is_landscape != dst_is_landscape:
            if auto_rotate == "cw":
                result = result.transpose(Image.Transpose.ROTATE_270)
            else:
                result = result.transpose(Image.Transpose.ROTATE_90)

    return result


def _resize_cover(
    image: Image.Image,
    target_w: int,
    target_h: int,
    anchor: tuple[float, float],
    resampling: Image.Resampling,
) -> Image.Image:
    src_w, src_h = image.size
    scale = max(target_w / src_w, target_h / src_h)
    scaled_w = max(target_w, int(round(src_w * scale)))
    scaled_h = max(target_h, int(round(src_h * scale)))
    resized = image.resize((scaled_w, scaled_h), resample=resampling)

    ax, ay = anchor
    left = int(round((scaled_w - target_w) * ax))
    top = int(round((scaled_h - target_h) * ay))
    left = max(0, min(scaled_w - target_w, left))
    top = max(0, min(scaled_h - target_h, top))
    return resized.crop((left, top, left + target_w, top + target_h))


def _resize_fit_inside(
    image: Image.Image,
    target_w: int,
    target_h: int,
    resampling: Image.Resampling,
    allow_upscale: bool,
) -> Image.Image:
    src_w, src_h = image.size
    scale = min(target_w / src_w, target_h / src_h)
    if not allow_upscale:
        scale = min(1.0, scale)
    new_w = max(1, min(target_w, int(round(src_w * scale))))
    new_h = max(1, min(target_h, int(round(src_h * scale))))
    if (new_w, new_h) == (src_w, src_h):
        return image.copy()
    return image.resize((new_w, new_h), resample=resampling)


def _paste_with_anchor(
    background: Image.Image,
    foreground: Image.Image,
    anchor: tuple[float, float],
) -> Image.Image:
    bg_w, bg_h = background.size
    fg_w, fg_h = foreground.size
    ax, ay = anchor
    x = int(round((bg_w - fg_w) * ax))
    y = int(round((bg_h - fg_h) * ay))
    out = background.copy()
    out.paste(foreground, (x, y))
    return out


def preprocess_image(
    image: Image.Image,
    options: PreprocessOptions | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    size: SizeInput | None = None,
    fit: FitMode | str | None = None,
    anchor: AnchorInput | None = None,
    pad_color: ColorInput | None = None,
    blur_radius: float | None = None,
    blur_brightness: float | None = None,
    auto_rotate: AutoRotateInput = None,
    rotate: int | None = None,
    exif_transpose: bool | None = None,
    resample: str | None = None,
    allow_upscale: bool | None = None,
) -> Image.Image:
    base = options or PreprocessOptions()
    target_w, target_h = parse_size(
        size=size,
        width=width if width is not None else base.width,
        height=height if height is not None else base.height,
    )
    fit_mode = parse_fit_mode(fit if fit is not None else base.fit)
    anchor_xy = parse_anchor(anchor if anchor is not None else base.anchor)
    resampling = parse_resample(resample if resample is not None else base.resample)
    auto_rot = _parse_auto_rotate(
        auto_rotate if auto_rotate is not None else base.auto_rotate
    )
    rot_deg = rotate if rotate is not None else base.rotate
    do_exif = exif_transpose if exif_transpose is not None else base.exif_transpose
    do_upscale = allow_upscale if allow_upscale is not None else base.allow_upscale
    b_radius = blur_radius if blur_radius is not None else base.blur_radius
    b_bright = blur_brightness if blur_brightness is not None else base.blur_brightness
    raw_pad = pad_color if pad_color is not None else base.pad_color

    img = ImageOps.exif_transpose(image) if do_exif else image.copy()
    img = _apply_rotations(img, target_w, target_h, rot_deg, auto_rot)

    # Flatten alpha before border color sampling so transparent edges do not skew 'auto'.
    bg_for_alpha = (
        (255, 255, 255)
        if isinstance(raw_pad, str) and raw_pad.strip().lower() == "auto"
        else resolve_pad_color(raw_pad, None)
    )
    rgb = _flatten_alpha(img, bg_for_alpha)
    pad_rgb = resolve_pad_color(raw_pad, rgb)

    if fit_mode is FitMode.COVER:
        out = _resize_cover(rgb, target_w, target_h, anchor_xy, resampling)
    elif fit_mode is FitMode.STRETCH:
        out = rgb.resize((target_w, target_h), resample=resampling)
    elif fit_mode is FitMode.FIT_INSIDE:
        out = _resize_fit_inside(rgb, target_w, target_h, resampling, do_upscale)
    elif fit_mode is FitMode.CONTAIN:
        fg = _resize_fit_inside(rgb, target_w, target_h, resampling, do_upscale)
        bg = Image.new("RGB", (target_w, target_h), pad_rgb)
        out = _paste_with_anchor(bg, fg, anchor_xy)
    elif fit_mode is FitMode.BLUR_PAD:
        fg = _resize_fit_inside(rgb, target_w, target_h, resampling, do_upscale)
        if fg.size == (target_w, target_h):
            out = fg
        else:
            bg = _resize_cover(rgb, target_w, target_h, anchor_xy, resampling)
            if b_radius > 0:
                bg = bg.filter(ImageFilter.GaussianBlur(radius=float(b_radius)))
            if b_bright != 1.0:
                bg = ImageEnhance.Brightness(bg).enhance(float(b_bright))
            out = _paste_with_anchor(bg, fg, anchor_xy)
    elif fit_mode is FitMode.CROP_ONLY:
        src_w, src_h = rgb.size
        ax, ay = anchor_xy
        crop_left = max(0, int(round((src_w - target_w) * ax)))
        crop_top = max(0, int(round((src_h - target_h) * ay)))
        crop_w = min(src_w, target_w)
        crop_h = min(src_h, target_h)
        cropped = rgb.crop((crop_left, crop_top, crop_left + crop_w, crop_top + crop_h))
        if cropped.size == (target_w, target_h):
            out = cropped
        else:
            bg = Image.new("RGB", (target_w, target_h), pad_rgb)
            out = _paste_with_anchor(bg, cropped, anchor_xy)
    else:
        raise ValueError(f"Unhandled fit mode: {fit_mode}")

    return out.convert("RGBA")
