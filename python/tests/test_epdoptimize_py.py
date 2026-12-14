from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageColor

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from epdoptimize_py import (
    DEFAULT_HEIGHT,
    DEFAULT_PALETTE,
    DEFAULT_WIDTH,
    EpdOptimizer,
    FitMode,
    convert_image,
    list_palettes,
    parse_size,
    preprocess_image,
    resolve_palette_name,
)
from epdoptimize_py.cli import main as cli_main


def _hex_set_to_rgb_set(hex_colors: list[str]) -> set[tuple[int, int, int]]:
    result: set[tuple[int, int, int]] = set()
    for color in hex_colors:
        r, g, b = ImageColor.getrgb(color)[:3]
        result.add((r, g, b))
    return result


def _unique_rgb_colors(image: Image.Image) -> set[tuple[int, int, int]]:
    rgb = image.convert("RGB")
    colors = rgb.getcolors(maxcolors=rgb.width * rgb.height)
    assert colors is not None
    return {color for _, color in colors}


def _make_quadrant_image(width: int, height: int) -> Image.Image:
    img = Image.new("RGB", (width, height))
    px = img.load()
    mid_x, mid_y = width // 2, height // 2
    for y in range(height):
        for x in range(width):
            if y < mid_y and x < mid_x:
                px[x, y] = (230, 30, 30)
            elif y < mid_y:
                px[x, y] = (30, 200, 50)
            elif x < mid_x:
                px[x, y] = (30, 60, 230)
            else:
                px[x, y] = (240, 220, 30)
    return img


def _make_gradient_image(width: int, height: int) -> Image.Image:
    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            r = int(255 * x / max(1, width - 1))
            g = int(255 * y / max(1, height - 1))
            b = int(255 * (1 - x / max(1, width - 1)))
            px[x, y] = (r, g, b)
    return img


class PaletteTests(unittest.TestCase):
    def test_default_palette_and_aliases(self) -> None:
        self.assertEqual(DEFAULT_PALETTE, "aitjcize-spectra6")
        self.assertIn("aitjcize-spectra6", list_palettes())
        self.assertEqual(resolve_palette_name("aitjcize spectra6"), "aitjcize-spectra6")
        self.assertEqual(resolve_palette_name("aitjcize_spectra6"), "aitjcize-spectra6")
        self.assertEqual(resolve_palette_name("aitjcizeSpectra6"), "aitjcize-spectra6")
        self.assertEqual(resolve_palette_name("generic-16-grayscale"), "trmnl-seeed-16-grayscale")

    def test_unknown_palette_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_palette_name("nonexistent-palette-xyz")


class PreprocessTests(unittest.TestCase):
    def test_parse_size_defaults_and_validation(self) -> None:
        self.assertEqual(parse_size(), (DEFAULT_WIDTH, DEFAULT_HEIGHT))
        self.assertEqual(parse_size(size="800x480"), (800, 480))
        self.assertEqual(parse_size(size=(400, 300)), (400, 300))
        with self.assertRaises(ValueError):
            parse_size(size="bad")
        with self.assertRaises(ValueError):
            parse_size(width=0, height=480)
        with self.assertRaises(ValueError):
            parse_size(width=5000, height=5000)

    def test_cover_respects_anchor(self) -> None:
        src = Image.new("RGB", (100, 300), (0, 0, 255))
        for y in range(150):
            for x in range(100):
                src.putpixel((x, y), (255, 0, 0))

        top_crop = preprocess_image(src, width=100, height=100, fit=FitMode.COVER, anchor="top")
        bottom_crop = preprocess_image(src, width=100, height=100, fit="cover", anchor="bottom")
        self.assertEqual(top_crop.size, (100, 100))
        self.assertEqual(top_crop.getpixel((50, 50))[:3], (255, 0, 0))
        self.assertEqual(bottom_crop.getpixel((50, 50))[:3], (0, 0, 255))

    def test_contain_explicit_and_auto_pad_color(self) -> None:
        src = Image.new("RGB", (100, 100), (10, 180, 20))
        contained = preprocess_image(
            src, width=200, height=100, fit="contain", pad_color="#112233"
        )
        self.assertEqual(contained.size, (200, 100))
        self.assertEqual(contained.getpixel((5, 50))[:3], (0x11, 0x22, 0x33))
        self.assertEqual(contained.getpixel((100, 50))[:3], (10, 180, 20))
        self.assertEqual(contained.getpixel((195, 50))[:3], (0x11, 0x22, 0x33))

        auto_pad = preprocess_image(
            src, width=200, height=100, fit="contain", pad_color="auto"
        )
        self.assertEqual(auto_pad.getpixel((5, 50))[:3], (10, 180, 20))

    def test_blur_pad_fills_margins_with_blurred_source(self) -> None:
        src = _make_quadrant_image(100, 200)
        out = preprocess_image(
            src, width=200, height=100, fit="blur_pad", blur_radius=8, blur_brightness=0.8
        )
        self.assertEqual(out.size, (200, 100))
        left_px = out.getpixel((5, 10))[:3]
        self.assertNotEqual(left_px, (255, 255, 255))
        self.assertGreater(left_px[0], left_px[1])

    def test_stretch_crop_only_and_fit_inside(self) -> None:
        src = _make_quadrant_image(100, 200)
        stretched = preprocess_image(src, width=200, height=100, fit="stretch")
        self.assertEqual(stretched.size, (200, 100))
        self.assertEqual(stretched.getpixel((10, 10))[:3], (230, 30, 30))
        self.assertEqual(stretched.getpixel((190, 90))[:3], (240, 220, 30))

        cropped = preprocess_image(
            src, width=160, height=80, fit="crop_only", pad_color="#000000"
        )
        self.assertEqual(cropped.size, (160, 80))
        self.assertEqual(cropped.getpixel((5, 40))[:3], (0, 0, 0))
        self.assertNotEqual(cropped.getpixel((80, 40))[:3], (0, 0, 0))

        fitted = preprocess_image(src, width=200, height=100, fit="fit_inside")
        self.assertEqual(fitted.size, (50, 100))

        no_up = preprocess_image(
            Image.new("RGB", (40, 20), (100, 100, 100)),
            width=200,
            height=100,
            fit="fit_inside",
            allow_upscale=False,
        )
        self.assertEqual(no_up.size, (40, 20))

    def test_auto_rotate_and_alpha_flattening(self) -> None:
        src = Image.new("RGB", (100, 200), (0, 255, 0))
        for y in range(100):
            for x in range(100):
                src.putpixel((x, y), (255, 0, 0))
        rotated = preprocess_image(
            src, width=200, height=100, fit="cover", auto_rotate="cw"
        )
        self.assertEqual(rotated.size, (200, 100))
        # After 90 deg CW rotation, former top (red) becomes the right side.
        self.assertEqual(rotated.getpixel((180, 50))[:3], (255, 0, 0))
        self.assertEqual(rotated.getpixel((20, 50))[:3], (0, 255, 0))

        rgba = Image.new("RGBA", (60, 40), (0, 0, 0, 0))
        flat = preprocess_image(rgba, width=60, height=40, pad_color="#FFFFFF")
        self.assertEqual(flat.getpixel((10, 10)), (255, 255, 255, 255))


class JsBridgeIntegrationTests(unittest.TestCase):
    def test_default_720x480_aitjcize_spectra6_device_and_preview(self) -> None:
        src = _make_gradient_image(180, 120)
        result = convert_image(src, output_mode="both")

        self.assertEqual((result.width, result.height), (720, 480))
        self.assertEqual(result.palette, "aitjcize-spectra6")
        self.assertIsNotNone(result.device_image)
        self.assertIsNotNone(result.preview_image)
        assert result.device_image is not None
        assert result.preview_image is not None

        allowed_device = _hex_set_to_rgb_set(result.device_colors)
        allowed_preview = _hex_set_to_rgb_set(result.calibrated_colors)
        self.assertEqual(len(allowed_device), 6)
        self.assertEqual(len(allowed_preview), 6)
        self.assertNotEqual(allowed_device, allowed_preview)

        device_colors_used = _unique_rgb_colors(result.device_image)
        preview_colors_used = _unique_rgb_colors(result.preview_image)
        self.assertTrue(device_colors_used.issubset(allowed_device))
        self.assertTrue(preview_colors_used.issubset(allowed_preview))
        self.assertGreater(len(device_colors_used), 2)

    def test_custom_palettes_and_js_options(self) -> None:
        src = _make_gradient_image(96, 64)

        res_hex = convert_image(
            src,
            size=(96, 64),
            palette=["#000000", "#FFFFFF", "#FF0000"],
            dithering_type="ordered",
            ordered_dithering_matrix=(4, 4),
        )
        used_hex = _unique_rgb_colors(res_hex.image)
        self.assertTrue(used_hex.issubset({(0, 0, 0), (255, 255, 255), (255, 0, 0)}))

        res_combined = convert_image(
            src,
            size=(64, 64),
            palette=[
                {"name": "black", "color": "#181818", "deviceColor": "#000000"},
                {"name": "white", "color": "#DCDCDC", "deviceColor": "#FFFFFF"},
            ],
            output_mode="both",
            dithering_type="blueNoise",
        )
        assert res_combined.device_image is not None
        assert res_combined.preview_image is not None
        self.assertTrue(
            _unique_rgb_colors(res_combined.device_image).issubset(
                {(0, 0, 0), (255, 255, 255)}
            )
        )
        self.assertTrue(
            _unique_rgb_colors(res_combined.preview_image).issubset(
                {(0x18, 0x18, 0x18), (0xDC, 0xDC, 0xDC)}
            )
        )

    def test_auto_mode_and_persistent_worker_consistency(self) -> None:
        src = _make_gradient_image(120, 80)

        single = convert_image(
            src,
            size=(120, 80),
            palette="aitjcize spectra6",
            auto=True,
            auto_intent="natural",
            processing_engine="js",
        )
        self.assertIsNotNone(single.suggestion)
        assert single.suggestion is not None
        self.assertIn("imageKind", single.suggestion)

        with EpdOptimizer() as opt:
            first = opt.convert(
                src,
                size=(120, 80),
                palette="aitjcize-spectra6",
                auto=True,
                auto_intent="natural",
                processing_engine="js",
            )
            second = opt.convert(
                _make_quadrant_image(80, 120),
                size=(120, 80),
                palette="generic-2-color-eink",
                fit="contain",
                pad_color="#FFFFFF",
                processing_preset="balanced",
                serpentine=True,
                color_matching="lab",
            )

        self.assertEqual(single.image.tobytes(), first.image.tobytes())
        self.assertEqual(second.image.size, (120, 80))
        self.assertTrue(
            _unique_rgb_colors(second.image).issubset(
                {(0, 0, 0), (255, 255, 255)}
            )
        )


class CliTests(unittest.TestCase):
    def test_cli_single_and_batch(self) -> None:
        self.assertEqual(cli_main(["--list-palettes"]), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_file = tmp / "sample.png"
            _make_quadrant_image(100, 200).save(src_file)

            out_file = tmp / "out.png"
            prev_file = tmp / "out_preview.png"
            code = cli_main(
                [
                    str(src_file),
                    str(out_file),
                    "--fit",
                    "blur_pad",
                    "--preview-output",
                    str(prev_file),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_file.is_file())
            self.assertTrue(prev_file.is_file())
            with Image.open(out_file) as im:
                self.assertEqual(im.size, (720, 480))

            batch_in = tmp / "in_dir"
            batch_out = tmp / "out_dir"
            batch_in.mkdir()
            _make_gradient_image(80, 80).save(batch_in / "a.png")
            _make_quadrant_image(120, 60).save(batch_in / "b.jpg")

            code_batch = cli_main(
                [
                    str(batch_in),
                    str(batch_out),
                    "--size",
                    "160x120",
                    "--palette",
                    "spectra6",
                    "--fit",
                    "contain",
                    "--pad-color",
                    "auto",
                ]
            )
            self.assertEqual(code_batch, 0)
            self.assertTrue((batch_out / "a.png").is_file())
            self.assertTrue((batch_out / "b.png").is_file())
            with Image.open(batch_out / "a.png") as im:
                self.assertEqual(im.size, (160, 120))


if __name__ == "__main__":
    unittest.main()
