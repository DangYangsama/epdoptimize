from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

DEFAULT_PALETTE = "aitjcize-spectra6"

PaletteEntry = Mapping[str, str]
PaletteInput = Union[str, Sequence[str], Sequence[PaletteEntry]]

_HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

_FALLBACK_PALETTES: tuple[str, ...] = (
    "default",
    "generic-2-color-eink",
    "generic-3-color-red",
    "generic-3-color-yellow",
    "generic-4-color-eink",
    "generic-4-grayscale",
    "trmnl-seeed-16-grayscale",
    "gameboy",
    "spectra6legacy",
    "spectra6",
    "spectra6-boeber",
    "spectra6-original",
    "spectra6-original-preview",
    "aitjcize-spectra6",
    "spectra35-experimental",
    "acep",
)

_PALETTE_ALIASES: dict[str, str] = {
    "aitjcizespectra6": "aitjcize-spectra6",
    "aitjcizespectra6palette": "aitjcize-spectra6",
    "spectra6palette": "spectra6",
    "spectra6legacy": "spectra6legacy",
    "spectra6legacypalette": "spectra6legacy",
    "spectra6boeber": "spectra6-boeber",
    "spectra6original": "spectra6-original",
    "spectra6originalpreview": "spectra6-original-preview",
    "spectra35": "spectra35-experimental",
    "spectra35experimental": "spectra35-experimental",
    "aceppalette": "acep",
    "generic2coloreink": "generic-2-color-eink",
    "generic3colorred": "generic-3-color-red",
    "generic3coloryellow": "generic-3-color-yellow",
    "generic4coloreink": "generic-4-color-eink",
    "generic4grayscale": "generic-4-grayscale",
    "generic16grayscale": "trmnl-seeed-16-grayscale",
    "genericsixteengrayscale": "trmnl-seeed-16-grayscale",
    "trmnlseeed16grayscale": "trmnl-seeed-16-grayscale",
    "bw": "generic-2-color-eink",
    "bwr": "generic-3-color-red",
    "bwy": "generic-3-color-yellow",
    "bwry": "generic-4-color-eink",
    "gray4": "generic-4-grayscale",
    "gray16": "trmnl-seeed-16-grayscale",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def load_builtin_palettes(repo_root: Path | None = None) -> dict[str, list[dict[str, str]]]:
    root = repo_root or _repo_root()
    json_path = root / "src" / "dither" / "data" / "default-palettes.json"
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {}


def list_palettes(repo_root: Path | None = None) -> list[str]:
    loaded = load_builtin_palettes(repo_root)
    if loaded:
        return list(loaded.keys())
    return list(_FALLBACK_PALETTES)


def resolve_palette_name(name: str, repo_root: Path | None = None) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Palette name must be a non-empty string.")

    available = list_palettes(repo_root)
    lowered = name.strip().lower()
    if lowered in available:
        return lowered

    normalized = _normalize_key(name)
    if normalized in _PALETTE_ALIASES:
        target = _PALETTE_ALIASES[normalized]
        if target in available:
            return target

    for candidate in available:
        if _normalize_key(candidate) == normalized:
            return candidate

    available_str = ", ".join(available)
    raise ValueError(
        f"Unknown palette {name!r}. Built-in palettes: {available_str}"
    )


def _normalize_hex(color: str) -> str:
    if not isinstance(color, str) or not _HEX_COLOR_RE.match(color.strip()):
        raise ValueError(f"Invalid hex color: {color!r}")
    cleaned = color.strip()
    return cleaned if cleaned.startswith("#") else f"#{cleaned}"


def normalize_palette_input(
    palette: PaletteInput,
    repo_root: Path | None = None,
) -> Any:
    if isinstance(palette, str):
        return resolve_palette_name(palette, repo_root=repo_root)

    if isinstance(palette, Sequence) and not isinstance(palette, (bytes, bytearray)):
        if len(palette) == 0:
            raise ValueError("Custom palette must contain at least one color.")

        first = palette[0]
        if isinstance(first, str):
            return [_normalize_hex(str(c)) for c in palette]

        if isinstance(first, Mapping):
            entries: list[dict[str, str]] = []
            for idx, item in enumerate(palette):
                if not isinstance(item, Mapping):
                    raise ValueError(
                        "Mixed types in palette sequence: expected all dicts or all hex strings."
                    )
                if "color" not in item:
                    raise ValueError(f"Palette entry #{idx} is missing 'color'.")
                color = _normalize_hex(str(item["color"]))
                device_color = _normalize_hex(
                    str(item.get("deviceColor", item.get("device_color", color)))
                )
                entry_name = str(item.get("name", f"color{idx}"))
                entries.append(
                    {
                        "name": entry_name,
                        "color": color,
                        "deviceColor": device_color,
                    }
                )
            return entries

    raise TypeError(
        "palette must be a built-in palette name (str), a list of hex colors, "
        "or a list of {'name', 'color', 'deviceColor'} dicts."
    )
