"""Command-line front-end for the improc toolkit.

Examples
--------
    python app.py "Fundamentals & Pixel Operations/image.jpg" --op info
    python app.py image.jpg --op gray --out gray.png --show
    python app.py image.jpg --op resize --width 400 --keep-aspect
    python app.py image.jpg --op canny --low 80 --high 160 --show
    python app.py image.jpg --op contours --min-area 50
    python app.py --batch ./images --op gray --outdir ./out
    python app.py --ops
"""

import argparse
import os
import sys

import cv2

from improc import basics, edges, enhance, filters, morph, utils
from improc.io import ImageLoadError, load_image, save_image

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".ppm",
    ".pgm",
)

OPERATIONS = {
    "info": "show resolution, channels and bit depth",
    "gray": "convert to grayscale",
    "resize": "resize with --width/--height/--scale",
    "blur": "gaussian blur (--ksize, --sigma)",
    "median": "median blur (--ksize)",
    "denoise": "non-local means denoising (--strength)",
    "sharpen": "unsharp mask (--amount)",
    "brightness": "adjust brightness/contrast (--brightness, --contrast)",
    "equalize": "global histogram equalization",
    "clahe": "adaptive histogram equalization (--clip, --tile)",
    "canny": "canny edges (--low, --high)",
    "sobel": "sobel gradient magnitude (--ksize)",
    "threshold": "binarize (--method binary|otsu|adaptive)",
    "contours": "find and draw contours (--min-area)",
    "morph": "morphology (--morph dilate|erode|open|close, --kernel)",
}

EXAMPLES = """examples:
  python app.py photo.jpg --op info
  python app.py photo.jpg --op gray --out gray.png
  python app.py photo.jpg --op resize --width 400 --keep-aspect
  python app.py photo.jpg --op canny --low 80 --high 160 --show
  python app.py --batch ./images --op gray --outdir ./out
  python app.py --ops
"""


def build_parser():
    parser = argparse.ArgumentParser(
        prog="app.py",
        description="Image processing from the command line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EXAMPLES,
    )
    parser.add_argument("input", nargs="?", help="input image path or http(s) URL")
    parser.add_argument("--batch", metavar="DIR", help="process every image inside DIR")
    parser.add_argument("--ops", action="store_true", help="list operations and exit")
    parser.add_argument("--op", choices=sorted(OPERATIONS), help="operation to run")
    parser.add_argument("--out", help="output path (single image mode)")
    parser.add_argument("--outdir", help="output directory (batch mode)")
    parser.add_argument("--show", action="store_true", help="show a before/after window")
    parser.add_argument("--quiet", action="store_true", help="only print errors")

    group = parser.add_argument_group("resize")
    group.add_argument("--width", type=int)
    group.add_argument("--height", type=int)
    group.add_argument("--scale", type=float)
    group.add_argument(
        "--no-keep-aspect",
        dest="keep_aspect",
        action="store_false",
        help="stretch instead of fitting inside --width x --height",
    )

    group = parser.add_argument_group("filters")
    group.add_argument("--ksize", type=int, default=5, help="kernel size (default 5)")
    group.add_argument("--sigma", type=float, default=0.0)
    group.add_argument("--strength", type=int, default=10, help="denoise strength")
    group.add_argument("--amount", type=float, default=1.0, help="sharpen amount")

    group = parser.add_argument_group("enhancement")
    group.add_argument("--brightness", type=int, default=0)
    group.add_argument("--contrast", type=float, default=1.0)
    group.add_argument("--clip", type=float, default=2.0, help="CLAHE clip limit")
    group.add_argument("--tile", type=int, default=8, help="CLAHE tile grid size")

    group = parser.add_argument_group("edges / threshold")
    group.add_argument("--low", type=int, default=100, help="canny low threshold")
    group.add_argument("--high", type=int, default=200, help="canny high threshold")
    group.add_argument(
        "--method", choices=sorted(edges.THRESHOLD_METHODS), default="otsu"
    )
    group.add_argument("--value", type=int, default=127, help="binary threshold value")
    group.add_argument("--block", type=int, default=11, help="adaptive block size")
    group.add_argument("--c-value", type=float, default=2.0, help="adaptive constant")
    group.add_argument(
        "--min-area", type=float, default=0.0, help="ignore smaller contours"
    )

    group = parser.add_argument_group("morphology")
    group.add_argument("--morph", choices=sorted(morph.MORPH_OPS), default="dilate")
    group.add_argument("--kernel", type=int, default=3)
    group.add_argument("--iterations", type=int, default=1)

    parser.set_defaults(keep_aspect=True)
    return parser


def format_info(data):
    return "\n".join(
        [
            f"resolution : {data['resolution']} ({data['megapixels']} MP)",
            f"channels   : {data['channels']}",
            f"dtype      : {data['dtype']}",
            f"bit depth  : {data['bit_depth']} bit/channel",
        ]
    )


def run_operation(op, image, args):
    """Apply ``op`` and return ``(result_image, summary)``.

    ``result_image`` is ``None`` for ``info``, which has nothing to save.
    """
    if op == "info":
        return None, format_info(basics.info(image))

    if op == "gray":
        return basics.to_gray(image), ""

    if op == "resize":
        if args.width is None and args.height is None and args.scale is None:
            raise ValueError("resize needs --width, --height or --scale")
        result = basics.resize(
            image, args.width, args.height, args.scale, keep_aspect=args.keep_aspect
        )
        return result, (
            f"resized {basics.info(image)['resolution']} -> "
            f"{basics.info(result)['resolution']}"
        )

    if op == "blur":
        return filters.gaussian_blur(image, args.ksize, args.sigma), ""

    if op == "median":
        return filters.median_blur(image, args.ksize), ""

    if op == "denoise":
        return filters.denoise(image, args.strength), ""

    if op == "sharpen":
        return filters.sharpen(image, args.amount), ""

    if op == "brightness":
        result = enhance.adjust_brightness_contrast(
            image, args.brightness, args.contrast
        )
        return result, ""

    if op == "equalize":
        return enhance.equalize_hist(image), ""

    if op == "clahe":
        return enhance.clahe(image, args.clip, args.tile), ""

    if op == "canny":
        return edges.canny(image, args.low, args.high), ""

    if op == "sobel":
        return edges.sobel(image, args.ksize), ""

    if op == "threshold":
        result = edges.threshold(
            image, args.method, args.value, args.block, args.c_value
        )
        return result, f"threshold method: {args.method}"

    if op == "contours":
        found = edges.detect_contours(image, args.min_area)
        annotated = edges.draw_contours(image, found)
        summary = f"contours found: {len(found)}"
        areas = edges.contour_areas(found)[:5]
        if areas:
            summary += " | largest areas: " + ", ".join(f"{a:.0f}" for a in areas)
        return annotated, summary

    if op == "morph":
        result = morph.morphology(image, args.morph, args.kernel, args.iterations)
        return result, f"morphology: {args.morph}"

    raise ValueError(f"unknown operation {op!r}")


def default_output(source, op):
    if source.lower().startswith(("http://", "https://")):
        stem = "output"
    else:
        stem = os.path.splitext(os.path.basename(source))[0]
    return f"{stem}_{op}.png"


def show_pair(before, after, title):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("warning: matplotlib is not installed, skipping --show", file=sys.stderr)
        return

    pair = utils.side_by_side(before, after, labels=("Input", title))
    plt.figure(figsize=(12, 5))
    plt.imshow(utils.to_rgb(pair))
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def run_single(args):
    image = load_image(args.input)
    result, summary = run_operation(args.op, image, args)

    if summary and not args.quiet:
        print(summary)
    if result is None:
        return 0

    output = args.out or default_output(args.input, args.op)
    save_image(output, result)
    if not args.quiet:
        print(f"saved: {output}")

    if args.show:
        show_pair(image, result, args.op)
    return 0


def run_batch(args):
    if not os.path.isdir(args.batch):
        raise ValueError(f"not a directory: {args.batch}")
    if not args.outdir:
        raise ValueError("--outdir is required in batch mode")

    names = sorted(
        name
        for name in os.listdir(args.batch)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    )
    if not names:
        raise ValueError(f"no images found in {args.batch}")

    os.makedirs(args.outdir, exist_ok=True)
    done = 0

    for name in names:
        path = os.path.join(args.batch, name)
        image = load_image(path)
        result, summary = run_operation(args.op, image, args)

        if summary and not args.quiet:
            print(f"{name}: {summary}")
        if result is None:
            continue

        stem = os.path.splitext(name)[0]
        output = os.path.join(args.outdir, f"{stem}_{args.op}.png")
        save_image(output, result)
        done += 1
        if not args.quiet:
            print(f"{name} -> {output}")

    if not args.quiet:
        print(f"done: {done} image(s)")
    return 0


def print_operations():
    width = max(len(name) for name in OPERATIONS)
    for name in sorted(OPERATIONS):
        print(f"  {name:<{width}}  {OPERATIONS[name]}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ops:
        print_operations()
        return 0

    if bool(args.input) == bool(args.batch):
        parser.error("give exactly one input: a file/URL or --batch DIR")
    if not args.op:
        parser.error("--op is required (run with --ops to see the list)")

    try:
        return run_batch(args) if args.batch else run_single(args)
    except (ImageLoadError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
