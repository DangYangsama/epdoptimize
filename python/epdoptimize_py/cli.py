from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .optimizer import EpdOptimizer
from .palettes import DEFAULT_PALETTE, list_palettes, load_builtin_palettes
from .preprocess import DEFAULT_HEIGHT, DEFAULT_WIDTH, FitMode

_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".jfif",
    ".jpe",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".gif",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epdoptimize-py",
        description=(
            "Convert images for e-paper displays by invoking epdoptimize's "
            "original JS/WASM dithering & tone-mapping algorithms."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Input image file or directory (for batch conversion).",
    )
    parser.add_argument(
        "output",
        nargs="?",
        help="Output image file (or directory when input is a directory). "
        "Defaults to '<input_stem>_epd.png'.",
    )

    res_group = parser.add_argument_group("Output resolution (default 720x480)")
    res_group.add_argument(
        "-s",
        "--size",
        default=None,
        help=f"Target resolution as WxH (default: {DEFAULT_WIDTH}x{DEFAULT_HEIGHT}).",
    )
    res_group.add_argument("--width", type=int, default=None, help="Target width in pixels.")
    res_group.add_argument("--height", type=int, default=None, help="Target height in pixels.")

    pal_group = parser.add_argument_group(f"Palette (default {DEFAULT_PALETTE})")
    pal_group.add_argument(
        "-p",
        "--palette",
        default=DEFAULT_PALETTE,
        help=f"Built-in palette name or alias (default: {DEFAULT_PALETTE}).",
    )
    pal_group.add_argument(
        "--custom-palette",
        default=None,
        help="Comma-separated hex colors (e.g. '#000000,#FFFFFF,#FF0000') "
        "or JSON array of hex strings / palette entry objects.",
    )
    pal_group.add_argument(
        "--device-colors-palette",
        default=None,
        help="Optional override palette name or comma-separated hex colors for device export.",
    )
    pal_group.add_argument(
        "--list-palettes",
        action="store_true",
        help="List all built-in palettes and exit.",
    )

    pre_group = parser.add_argument_group("Aspect-ratio & preprocessing options")
    pre_group.add_argument(
        "--fit",
        default=FitMode.COVER.value,
        choices=[m.value for m in FitMode],
        help=(
            "Aspect-ratio mismatch strategy: "
            "'cover' (scale & crop to fill, default), "
            "'contain' (scale to fit & pad margins), "
            "'blur_pad' (scale to fit & fill margins with blurred image), "
            "'stretch' (distort directly to target size), "
            "'crop_only' (1:1 crop/pad without scaling), "
            "'fit_inside' (scale to fit within bounds without padding)."
        ),
    )
    pre_group.add_argument(
        "--anchor",
        default="center",
        help="Crop/placement anchor: center, top, bottom, left, right, top-left, "
        "top-right, bottom-left, bottom-right, or 'x,y' in 0..1 (default: center).",
    )
    pre_group.add_argument(
        "--pad-color",
        default="#FFFFFF",
        help="Margin color for contain/crop_only and alpha flattening: hex/CSS color "
        "or 'auto' to sample image border average (default: #FFFFFF).",
    )
    pre_group.add_argument(
        "--blur-radius",
        type=float,
        default=24.0,
        help="Gaussian blur radius for --fit blur_pad (default: 24.0).",
    )
    pre_group.add_argument(
        "--blur-brightness",
        type=float,
        default=0.85,
        help="Background brightness factor for --fit blur_pad (default: 0.85).",
    )
    pre_group.add_argument(
        "--auto-rotate",
        default="none",
        choices=["none", "cw", "ccw"],
        help="Auto-rotate 90 deg when input orientation mismatches target (default: none).",
    )
    pre_group.add_argument(
        "--rotate",
        type=int,
        default=0,
        choices=[0, 90, 180, 270],
        help="Manual clockwise rotation in degrees before fitting (default: 0).",
    )
    pre_group.add_argument(
        "--no-exif-transpose",
        action="store_true",
        help="Disable automatic EXIF orientation correction.",
    )
    pre_group.add_argument(
        "--resample",
        default="lanczos",
        choices=["lanczos", "bicubic", "bilinear", "nearest", "box", "hamming"],
        help="Resampling filter for resizing (default: lanczos).",
    )
    pre_group.add_argument(
        "--no-upscale",
        action="store_true",
        help="Prevent upscaling smaller images in contain/blur_pad/fit_inside modes.",
    )

    alg_group = parser.add_argument_group("epdoptimize JS algorithm options")
    alg_group.add_argument(
        "--output-mode",
        default="device",
        choices=["device", "preview", "both"],
        help="Output native device colors ('device', default), calibrated display "
        "preview ('preview'), or 'both' (requires --preview-output for single file).",
    )
    alg_group.add_argument(
        "--preview-output",
        default=None,
        help="Optional path to also save the calibrated display preview image.",
    )
    alg_group.add_argument(
        "--preset",
        dest="processing_preset",
        default=None,
        help="Processing preset: balanced, dynamic, vivid, soft, grayscale, restore, posterScan.",
    )
    alg_group.add_argument(
        "--auto",
        action="store_true",
        help="Use epdoptimize's automatic image classification & option recommendation.",
    )
    alg_group.add_argument(
        "--auto-intent",
        default=None,
        choices=["natural", "vivid", "readable", "faithful", "lowNoise"],
        help="Optional intent hint when --auto is enabled.",
    )
    alg_group.add_argument(
        "--dithering-type",
        default=None,
        help="Dithering algorithm (e.g. errorDiffusion, ordered, blueNoise, riemersma, quantizationOnly).",
    )
    alg_group.add_argument(
        "--matrix",
        dest="error_diffusion_matrix",
        default=None,
        help="Error diffusion kernel (e.g. floydSteinberg, sierra3, stucki, jarvis, atkinson, burkes).",
    )
    alg_group.add_argument(
        "--serpentine",
        action="store_true",
        default=None,
        help="Enable serpentine scanning for error diffusion.",
    )
    alg_group.add_argument(
        "--color-matching",
        default=None,
        choices=["rgb", "lab", "chroma"],
        help="Color distance model for palette matching.",
    )
    alg_group.add_argument(
        "--protect-text",
        action="store_true",
        default=None,
        help="Enable experimental automatic text & graphics protection.",
    )
    alg_group.add_argument(
        "--engine",
        dest="processing_engine",
        default=None,
        choices=["auto", "js", "wasm"],
        help="Processing engine for supported hot paths (default: auto).",
    )
    alg_group.add_argument(
        "--options-json",
        default=None,
        help="Additional JS DitherImageOptions as a JSON object string.",
    )
    alg_group.add_argument(
        "--node",
        default="node",
        help="Path to the Node.js executable (default: node).",
    )
    alg_group.add_argument(
        "--auto-build",
        action="store_true",
        help="Automatically run `npm run build` if dist/index.mjs is missing.",
    )
    return parser


def _parse_palette_arg(raw: str) -> object:
    stripped = raw.strip()
    if stripped.startswith("["):
        return json.loads(stripped)
    if "," in stripped:
        return [part.strip() for part in stripped.split(",") if part.strip()]
    return stripped


def _print_palettes() -> None:
    loaded = load_builtin_palettes()
    names = list_palettes()
    print(f"Built-in palettes (default: {DEFAULT_PALETTE}):")
    for name in names:
        entries = loaded.get(name, [])
        if entries:
            colors = ", ".join(f"{e['name']}({e['color']}->{e['deviceColor']})" for e in entries[:6])
            suffix = f", ... (+{len(entries) - 6} more)" if len(entries) > 6 else ""
            print(f"  - {name} [{len(entries)} colors]: {colors}{suffix}")
        else:
            print(f"  - {name}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_palettes:
        _print_palettes()
        return 0

    if not args.input:
        parser.error("the following arguments are required: input (or use --list-palettes)")

    palette = (
        _parse_palette_arg(args.custom_palette)
        if args.custom_palette
        else args.palette
    )
    device_palette = (
        _parse_palette_arg(args.device_colors_palette)
        if args.device_colors_palette
        else None
    )
    extra_options = None
    if args.options_json:
        extra_options = json.loads(args.options_json)
        if not isinstance(extra_options, dict):
            parser.error("--options-json must decode to a JSON object.")

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input path does not exist: {input_path}", file=sys.stderr)
        return 2

    common_kwargs = dict(
        width=args.width,
        height=args.height,
        size=args.size,
        palette=palette,
        device_colors_palette=device_palette,
        fit=args.fit,
        anchor=args.anchor,
        pad_color=args.pad_color,
        blur_radius=args.blur_radius,
        blur_brightness=args.blur_brightness,
        auto_rotate=args.auto_rotate,
        rotate=args.rotate,
        exif_transpose=not args.no_exif_transpose,
        resample=args.resample,
        allow_upscale=not args.no_upscale,
        output_mode=args.output_mode,
        auto=args.auto,
        auto_intent=args.auto_intent,
        processing_preset=args.processing_preset,
        dithering_type=args.dithering_type,
        error_diffusion_matrix=args.error_diffusion_matrix,
        serpentine=args.serpentine,
        color_matching=args.color_matching,
        protect_text_and_graphics=args.protect_text,
        processing_engine=args.processing_engine,
        extra_options=extra_options,
    )

    if input_path.is_dir():
        out_dir = Path(args.output) if args.output else input_path / "epd_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not files:
            print(f"No image files found in {input_path}", file=sys.stderr)
            return 1

        with EpdOptimizer(
            node_executable=args.node,
            auto_build=args.auto_build,
        ) as optimizer:
            for src in files:
                dst = out_dir / f"{src.stem}.png"
                preview_dst = (
                    out_dir / f"{src.stem}_preview.png"
                    if args.output_mode == "both"
                    else None
                )
                result = optimizer.convert(
                    src,
                    output_path=dst,
                    preview_output_path=preview_dst,
                    **common_kwargs,
                )
                print(f"Converted {src.name} -> {dst} ({result.width}x{result.height})")
        return 0

    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}_epd.png")
    )
    preview_path = Path(args.preview_output) if args.preview_output else None
    if args.output_mode == "both" and preview_path is None:
        preview_path = output_path.with_name(f"{output_path.stem}_preview{output_path.suffix}")

    optimizer = EpdOptimizer(
        node_executable=args.node,
        auto_build=args.auto_build,
    )
    result = optimizer.convert(
        input_path,
        output_path=output_path,
        preview_output_path=preview_path,
        **common_kwargs,
    )
    msg = f"Saved {output_path} ({result.width}x{result.height}, palette={result.palette})"
    if preview_path is not None:
        msg += f" and preview {preview_path}"
    if result.suggestion:
        msg += f" [auto: {result.suggestion.get('imageKind')}]"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
