"""Named pipeline presets.

Built-in presets are defined in code; user presets are stored as JSON in
``~/.improc_presets.json`` (override with the ``IMPROC_PRESETS`` environment
variable).
"""

import json
import os

from . import pipeline

BUILTIN_PRESETS = {
    "sketch": "gray,blur(ksize=5),canny(low=50,high=150)",
    "cartoon": "blur(ksize=7),kmeans(colors=8)",
    "document": "gray,clahe,threshold(method=otsu)",
    "sharpen": "sharpen(amount=1.5,radius=3)",
    "denoise": "denoise(strength=10)",
    "vintage": "brightness(brightness=15,contrast=0.85),noise(kind=gaussian,level=6)",
    "invert-ish": "fft(fft_kind=highpass,fft_radius=40)",
}


def presets_file():
    return os.environ.get(
        "IMPROC_PRESETS", os.path.join(os.path.expanduser("~"), ".improc_presets.json")
    )


def load_presets(path=None):
    """Return all presets (built-ins updated with user presets)."""
    path = path or presets_file()
    presets = dict(BUILTIN_PRESETS)
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(f"could not read presets file {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"presets file {path} must contain a JSON object")
        for name, value in data.items():
            if isinstance(value, str):
                presets[name] = value
    return presets


def get_preset(name, path=None):
    """Return the pipeline string for ``name`` or raise ``ValueError``."""
    presets = load_presets(path)
    if name not in presets:
        available = ", ".join(sorted(presets))
        raise ValueError(
            f"unknown preset {name!r} (available: {available}; use --list-presets)"
        )
    return presets[name]


def save_preset(name, pipeline_text, path=None):
    """Validate and store a user preset. Returns its pipeline string."""
    name = str(name).strip()
    if not name:
        raise ValueError("preset name cannot be empty")
    if any(character in name for character in ",()="):
        raise ValueError("preset name cannot contain commas, parentheses or '='")
    text = str(pipeline_text).strip()
    pipeline.validate_pipeline(text)

    path = path or presets_file()
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)

    data = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                data = {key: value for key, value in loaded.items() if isinstance(value, str)}
        except (OSError, ValueError):
            data = {}
    data[name] = text
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return text


def format_presets(presets=None):
    presets = presets if presets is not None else load_presets()
    width = max((len(name) for name in presets), default=4)
    lines = []
    for name in sorted(presets):
        source = "built-in" if BUILTIN_PRESETS.get(name) == presets[name] else "user"
        lines.append(f"  {name:<{width}}  [{source}]  {presets[name]}")
    return "\n".join(lines)
