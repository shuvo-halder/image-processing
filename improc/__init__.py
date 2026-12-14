"""improc — a small, reusable image-processing toolkit.

Every function in this package takes a numpy image and returns a new image.
Nothing here prints, shows or saves on its own, so the exact same code runs
locally (app.py) and inside Google Colab (colab_demo.ipynb).
"""

from . import (
    analysis,
    apps,
    basics,
    color,
    compose,
    edges,
    enhance,
    features,
    filters,
    freq,
    geometry,
    io,
    ml,
    morph,
    noise,
    ops,
    pipeline,
    presets,
    segment,
    stitch,
    ui,
    utils,
    video,
)

__all__ = [
    "analysis",
    "apps",
    "basics",
    "color",
    "compose",
    "edges",
    "enhance",
    "features",
    "filters",
    "freq",
    "geometry",
    "io",
    "ml",
    "morph",
    "noise",
    "ops",
    "pipeline",
    "presets",
    "segment",
    "stitch",
    "ui",
    "utils",
    "video",
]
__version__ = "0.1.0"
