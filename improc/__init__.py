"""improc — a small, reusable image-processing toolkit.

Every function in this package takes a numpy image and returns a new image.
Nothing here prints, shows or saves on its own, so the exact same code runs
locally (app.py) and inside Google Colab (colab_demo.ipynb).
"""

from . import (
    basics,
    color,
    compose,
    edges,
    enhance,
    filters,
    geometry,
    io,
    morph,
    noise,
    ops,
    utils,
)

__all__ = [
    "basics",
    "color",
    "compose",
    "edges",
    "enhance",
    "filters",
    "geometry",
    "io",
    "morph",
    "noise",
    "ops",
    "utils",
]
__version__ = "0.1.0"
