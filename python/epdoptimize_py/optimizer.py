from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any, BinaryIO, Literal, Sequence, Union

from PIL import Image

from .palettes import DEFAULT_PALETTE, PaletteInput, normalize_palette_input
from .preprocess import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    AnchorInput,
    AutoRotateInput,
    ColorInput,
    FitMode,
    PreprocessOptions,
    SizeInput,
    parse_size,
    preprocess_image,
)

OutputMode = Literal["device", "preview", "both"]
ImageSource = Union[str, Path, Image.Image]

_HEADER_STRUCT = struct.Struct(">I")


class EpdOptimizeError(RuntimeError):
    pass


@dataclass
class ConversionResult:
    device_image: Image.Image | None
    preview_image: Image.Image | None
    preprocessed_image: Image.Image
    width: int
    height: int
    palette: Any
    calibrated_colors: list[str]
    device_colors: list[str]
    suggestion: dict[str, Any] | None = None

    @property
    def image(self) -> Image.Image:
        if self.device_image is not None:
            return self.device_image
        if self.preview_image is not None:
            return self.preview_image
        raise EpdOptimizeError("ConversionResult contains neither device nor preview image.")

    def save(
        self,
        output_path: str | Path,
        *,
        preview_path: str | Path | None = None,
        mode: Literal["RGB", "RGBA"] = "RGB",
        **save_kwargs: Any,
    ) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        primary = self.image.convert(mode) if mode else self.image
        primary.save(out, **save_kwargs)

        if preview_path is not None:
            if self.preview_image is None:
                raise ValueError(
                    "preview_image was not generated; pass output_mode='both' or 'preview'."
                )
            prev = Path(preview_path)
            prev.parent.mkdir(parents=True, exist_ok=True)
            img = self.preview_image.convert(mode) if mode else self.preview_image
            img.save(prev, **save_kwargs)

        return out


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bridge_script_path() -> Path:
    return Path(__file__).resolve().parent / "bridge.mjs"


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(
                f"Unexpected EOF from Node.js bridge: expected {n} bytes, got {len(buf)}."
            )
        buf.extend(chunk)
    return bytes(buf)


def _encode_request_frame(meta: dict[str, Any], rgba_bytes: bytes) -> bytes:
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    return _HEADER_STRUCT.pack(len(meta_bytes)) + meta_bytes + rgba_bytes


def _decode_response_bytes(raw: bytes) -> tuple[dict[str, Any], bytes]:
    if len(raw) < 4:
        raise EpdOptimizeError(
            f"Truncated response from Node.js bridge ({len(raw)} bytes)."
        )
    (meta_len,) = _HEADER_STRUCT.unpack_from(raw, 0)
    meta_end = 4 + meta_len
    if len(raw) < meta_end:
        raise EpdOptimizeError("Truncated metadata frame from Node.js bridge.")
    meta = json.loads(raw[4:meta_end].decode("utf-8"))
    return meta, raw[meta_end:]


def _decode_response_stream(stream: BinaryIO) -> tuple[dict[str, Any], bytes]:
    header = _read_exact(stream, 4)
    (meta_len,) = _HEADER_STRUCT.unpack(header)
    meta = json.loads(_read_exact(stream, meta_len).decode("utf-8"))
    if not meta.get("ok"):
        return meta, b""
    frame_bytes = int(meta["width"]) * int(meta["height"]) * 4
    count = (1 if meta.get("hasPreview") else 0) + (1 if meta.get("hasDevice") else 0)
    payload = _read_exact(stream, frame_bytes * count) if count > 0 else b""
    return meta, payload


def _build_dither_options(
    *,
    processing_preset: str | None = None,
    dithering_type: str | None = None,
    error_diffusion_matrix: str | None = None,
    serpentine: bool | None = None,
    color_matching: str | None = None,
    ordered_dithering_matrix: Sequence[int] | None = None,
    protect_text_and_graphics: bool | dict[str, Any] | None = None,
    processing_engine: str | None = None,
    extra_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    opts: dict[str, Any] = dict(extra_options) if extra_options else {}
    if processing_preset is not None:
        opts["processingPreset"] = processing_preset
    if dithering_type is not None:
        opts["ditheringType"] = dithering_type
    if error_diffusion_matrix is not None:
        opts["errorDiffusionMatrix"] = error_diffusion_matrix
    if serpentine is not None:
        opts["serpentine"] = bool(serpentine)
    if color_matching is not None:
        opts["colorMatching"] = color_matching
    if ordered_dithering_matrix is not None:
        opts["orderedDitheringMatrix"] = [int(x) for x in ordered_dithering_matrix]
    if protect_text_and_graphics is not None:
        opts["protectTextAndGraphics"] = protect_text_and_graphics
    if processing_engine is not None:
        opts["processingEngine"] = processing_engine
    return opts


class EpdOptimizer:
    def __init__(
        self,
        *,
        node_executable: str = "node",
        dist_path: str | Path | None = None,
        auto_build: bool = False,
        persistent: bool = False,
        timeout: float | None = 120.0,
    ) -> None:
        self.node_executable = node_executable
        self.repo_root = _repo_root()
        self.dist_path = (
            Path(dist_path).resolve()
            if dist_path is not None
            else (self.repo_root / "dist" / "index.mjs").resolve()
        )
        self.bridge_path = _bridge_script_path()
        self.auto_build = auto_build
        self.persistent = persistent
        self.timeout = timeout
        self._worker: subprocess.Popen[bytes] | None = None

    def _ensure_environment(self) -> str:
        node_bin = shutil.which(self.node_executable)
        if node_bin is None:
            raise EpdOptimizeError(
                f"Node.js executable {self.node_executable!r} was not found on PATH. "
                "Please install Node.js (v18+) to invoke epdoptimize's JS algorithms."
            )

        if not self.dist_path.is_file():
            if self.auto_build:
                npm_bin = shutil.which("npm")
                if npm_bin is None:
                    raise EpdOptimizeError(
                        f"{self.dist_path} does not exist and 'npm' was not found for auto_build."
                    )
                subprocess.run(
                    [npm_bin, "run", "build"],
                    cwd=str(self.repo_root),
                    check=True,
                )
            if not self.dist_path.is_file():
                raise FileNotFoundError(
                    f"Built epdoptimize bundle not found at {self.dist_path}. "
                    f"Run `npm run build` inside {self.repo_root} first (or pass auto_build=True)."
                )
        return node_bin

    def start(self) -> "EpdOptimizer":
        if self._worker is not None and self._worker.poll() is None:
            return self
        node_bin = self._ensure_environment()
        cmd = [
            node_bin,
            str(self.bridge_path),
            "--worker",
            "--dist",
            str(self.dist_path),
        ]
        self._worker = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return self

    def close(self) -> None:
        proc = self._worker
        self._worker = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe and not pipe.closed:
                    pipe.close()
            except OSError:
                pass

    def __enter__(self) -> "EpdOptimizer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _invoke_bridge(
        self, meta: dict[str, Any], rgba_bytes: bytes
    ) -> tuple[dict[str, Any], bytes]:
        frame = _encode_request_frame(meta, rgba_bytes)

        if self._worker is not None or self.persistent:
            if self._worker is None or self._worker.poll() is not None:
                self.start()
            assert self._worker is not None
            assert self._worker.stdin is not None
            assert self._worker.stdout is not None
            try:
                self._worker.stdin.write(frame)
                self._worker.stdin.flush()
                return _decode_response_stream(self._worker.stdout)
            except Exception as exc:
                stderr_text = ""
                if self._worker.stderr is not None:
                    try:
                        if self._worker.poll() is not None:
                            stderr_text = self._worker.stderr.read().decode(
                                "utf-8", errors="replace"
                            )
                    except OSError:
                        pass
                self.close()
                raise EpdOptimizeError(
                    f"Persistent Node.js bridge failed: {exc}"
                    + (f"\nBridge stderr:\n{stderr_text}" if stderr_text else "")
                ) from exc

        node_bin = self._ensure_environment()
        cmd = [node_bin, str(self.bridge_path), "--dist", str(self.dist_path)]
        completed = subprocess.run(
            cmd,
            input=frame,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self.timeout,
            check=False,
        )
        if not completed.stdout:
            stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
            raise EpdOptimizeError(
                f"Node.js bridge exited with code {completed.returncode} and produced no output."
                + (f"\nStderr:\n{stderr_text}" if stderr_text else "")
            )
        resp_meta, payload = _decode_response_bytes(completed.stdout)
        if completed.returncode != 0 and resp_meta.get("ok"):
            stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
            raise EpdOptimizeError(
                f"Node.js bridge exited with code {completed.returncode}.\n{stderr_text}"
            )
        return resp_meta, payload

    def convert(
        self,
        source: ImageSource,
        *,
        width: int | None = None,
        height: int | None = None,
        size: SizeInput | None = None,
        palette: PaletteInput = DEFAULT_PALETTE,
        device_colors_palette: PaletteInput | None = None,
        fit: FitMode | str = FitMode.COVER,
        anchor: AnchorInput = "center",
        pad_color: ColorInput = "#FFFFFF",
        blur_radius: float = 24.0,
        blur_brightness: float = 0.85,
        auto_rotate: AutoRotateInput = "none",
        rotate: int = 0,
        exif_transpose: bool = True,
        resample: str = "lanczos",
        allow_upscale: bool = True,
        preprocess_options: PreprocessOptions | None = None,
        output_mode: OutputMode = "device",
        auto: bool = False,
        auto_layered: bool = False,
        auto_intent: str | None = None,
        processing_preset: str | None = None,
        dithering_type: str | None = None,
        error_diffusion_matrix: str | None = None,
        serpentine: bool | None = None,
        color_matching: str | None = None,
        ordered_dithering_matrix: Sequence[int] | None = None,
        protect_text_and_graphics: bool | dict[str, Any] | None = None,
        processing_engine: str | None = None,
        skip_adjustments: bool = False,
        extra_options: dict[str, Any] | None = None,
        output_path: str | Path | None = None,
        preview_output_path: str | Path | None = None,
    ) -> ConversionResult:
        if output_mode not in ("device", "preview", "both"):
            raise ValueError(
                f"output_mode must be 'device', 'preview', or 'both'; got {output_mode!r}."
            )
        if preview_output_path is not None and output_mode == "device":
            output_mode = "both"

        resolved_palette = normalize_palette_input(palette, repo_root=self.repo_root)
        resolved_device_palette = (
            normalize_palette_input(device_colors_palette, repo_root=self.repo_root)
            if device_colors_palette is not None
            else None
        )

        base_w = preprocess_options.width if preprocess_options is not None else DEFAULT_WIDTH
        base_h = preprocess_options.height if preprocess_options is not None else DEFAULT_HEIGHT
        target_w, target_h = parse_size(
            size=size,
            width=width if width is not None else base_w,
            height=height if height is not None else base_h,
        )

        if isinstance(source, Image.Image):
            src_img = source
            should_close = False
        else:
            src_img = Image.open(source)
            should_close = True

        try:
            if preprocess_options is not None:
                preprocessed = preprocess_image(
                    src_img,
                    options=preprocess_options,
                    width=target_w,
                    height=target_h,
                )
            else:
                preprocessed = preprocess_image(
                    src_img,
                    width=target_w,
                    height=target_h,
                    fit=fit,
                    anchor=anchor,
                    pad_color=pad_color,
                    blur_radius=blur_radius,
                    blur_brightness=blur_brightness,
                    auto_rotate=auto_rotate,
                    rotate=rotate,
                    exif_transpose=exif_transpose,
                    resample=resample,
                    allow_upscale=allow_upscale,
                )
        finally:
            if should_close:
                src_img.close()

        out_w, out_h = preprocessed.size
        rgba_bytes = preprocessed.tobytes()

        dither_options = _build_dither_options(
            processing_preset=processing_preset,
            dithering_type=dithering_type,
            error_diffusion_matrix=error_diffusion_matrix,
            serpentine=serpentine,
            color_matching=color_matching,
            ordered_dithering_matrix=ordered_dithering_matrix,
            protect_text_and_graphics=protect_text_and_graphics,
            processing_engine=processing_engine,
            extra_options=extra_options,
        )

        request_meta: dict[str, Any] = {
            "width": out_w,
            "height": out_h,
            "palette": resolved_palette,
            "deviceColorsPalette": resolved_device_palette,
            "ditherOptions": dither_options,
            "auto": bool(auto),
            "autoLayered": bool(auto_layered),
            "autoIntent": auto_intent,
            "outputMode": output_mode,
            "skipAdjustments": bool(skip_adjustments),
        }

        resp_meta, payload = self._invoke_bridge(request_meta, rgba_bytes)
        if not resp_meta.get("ok"):
            err_msg = resp_meta.get("error", "Unknown error in epdoptimize JS bridge.")
            raise EpdOptimizeError(err_msg)

        frame_size = out_w * out_h * 4
        offset = 0
        preview_img: Image.Image | None = None
        device_img: Image.Image | None = None

        if resp_meta.get("hasPreview"):
            preview_img = Image.frombytes(
                "RGBA", (out_w, out_h), payload[offset : offset + frame_size]
            )
            offset += frame_size

        if resp_meta.get("hasDevice"):
            device_img = Image.frombytes(
                "RGBA", (out_w, out_h), payload[offset : offset + frame_size]
            )
            offset += frame_size

        result = ConversionResult(
            device_image=device_img,
            preview_image=preview_img,
            preprocessed_image=preprocessed,
            width=out_w,
            height=out_h,
            palette=resolved_palette,
            calibrated_colors=list(resp_meta.get("calibratedColors", [])),
            device_colors=list(resp_meta.get("deviceColors", [])),
            suggestion=resp_meta.get("suggestion"),
        )

        if output_path is not None:
            result.save(output_path, preview_path=preview_output_path)
        elif preview_output_path is not None and result.preview_image is not None:
            prev = Path(preview_output_path)
            prev.parent.mkdir(parents=True, exist_ok=True)
            result.preview_image.convert("RGB").save(prev)

        return result


def convert_image(
    source: ImageSource,
    output_path: str | Path | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    size: SizeInput | None = None,
    palette: PaletteInput = DEFAULT_PALETTE,
    device_colors_palette: PaletteInput | None = None,
    fit: FitMode | str = FitMode.COVER,
    anchor: AnchorInput = "center",
    pad_color: ColorInput = "#FFFFFF",
    blur_radius: float = 24.0,
    blur_brightness: float = 0.85,
    auto_rotate: AutoRotateInput = "none",
    rotate: int = 0,
    exif_transpose: bool = True,
    resample: str = "lanczos",
    allow_upscale: bool = True,
    output_mode: OutputMode = "device",
    auto: bool = False,
    auto_layered: bool = False,
    auto_intent: str | None = None,
    processing_preset: str | None = None,
    dithering_type: str | None = None,
    error_diffusion_matrix: str | None = None,
    serpentine: bool | None = None,
    color_matching: str | None = None,
    ordered_dithering_matrix: Sequence[int] | None = None,
    protect_text_and_graphics: bool | dict[str, Any] | None = None,
    processing_engine: str | None = None,
    skip_adjustments: bool = False,
    extra_options: dict[str, Any] | None = None,
    preview_output_path: str | Path | None = None,
    node_executable: str = "node",
    dist_path: str | Path | None = None,
    auto_build: bool = False,
) -> ConversionResult:
    optimizer = EpdOptimizer(
        node_executable=node_executable,
        dist_path=dist_path,
        auto_build=auto_build,
    )
    return optimizer.convert(
        source,
        width=width,
        height=height,
        size=size,
        palette=palette,
        device_colors_palette=device_colors_palette,
        fit=fit,
        anchor=anchor,
        pad_color=pad_color,
        blur_radius=blur_radius,
        blur_brightness=blur_brightness,
        auto_rotate=auto_rotate,
        rotate=rotate,
        exif_transpose=exif_transpose,
        resample=resample,
        allow_upscale=allow_upscale,
        output_mode=output_mode,
        auto=auto,
        auto_layered=auto_layered,
        auto_intent=auto_intent,
        processing_preset=processing_preset,
        dithering_type=dithering_type,
        error_diffusion_matrix=error_diffusion_matrix,
        serpentine=serpentine,
        color_matching=color_matching,
        ordered_dithering_matrix=ordered_dithering_matrix,
        protect_text_and_graphics=protect_text_and_graphics,
        processing_engine=processing_engine,
        skip_adjustments=skip_adjustments,
        extra_options=extra_options,
        output_path=output_path,
        preview_output_path=preview_output_path,
    )
