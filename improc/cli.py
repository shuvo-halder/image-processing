"""Command-line front-end for the improc toolkit.

Every operation and parameter flag is generated from the central registry in
:mod:`improc.ops`, so new operations show up here automatically.
"""

import argparse
import os
import sys

from improc import ops, utils
from improc.io import ImageLoadError, load_image, save_image
from improc.ops import OPERATIONS, collect_flag_specs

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

EXAMPLES = """examples:
  python app.py photo.jpg --op info
  python app.py photo.jpg --op gray --out gray.png
  python app.py photo.jpg --op resize --width 400
  python app.py photo.jpg --op canny --low 80 --high 160 --show
  python app.py --batch ./images --op gray --outdir ./out
  python app.py --ops
"""


def add_param_flags(container, specs):
    """Add one CLI flag per registry parameter."""
    for param in specs.values():
        flag = param.name.replace("_", "-")
        help_text = param.help + (" (required)" if param.required else "")
        kwargs = {"dest": param.name, "default": None, "help": help_text}

        if param.kind == "bool":
            if param.default:
                container.add_argument(f"--no-{flag}", action="store_false", **kwargs)
            else:
                container.add_argument(f"--{flag}", action="store_true", **kwargs)
        elif param.kind == "choice":
            container.add_argument(
                f"--{flag}", choices=sorted(param.choices), **kwargs
            )
        elif param.kind == "int":
            container.add_argument(f"--{flag}", type=int, **kwargs)
        elif param.kind == "float":
            container.add_argument(f"--{flag}", type=float, **kwargs)
        else:
            container.add_argument(f"--{flag}", **kwargs)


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
    parser.add_argument(
        "--op", help="operation to run, e.g. gray / canny (see --ops)"
    )
    parser.add_argument("--out", help="output path (single image mode)")
    parser.add_argument("--outdir", help="output directory (batch mode)")
    parser.add_argument("--show", action="store_true", help="show a before/after window")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="also save a before/after comparison image",
    )
    parser.add_argument("--quiet", action="store_true", help="only print errors")

    specs = collect_flag_specs(OPERATIONS)
    group = parser.add_argument_group("operation parameters")
    add_param_flags(group, specs)
    return parser


def explicit_values(args, specs=None):
    """Parameter values the user actually passed on the command line."""
    specs = specs if specs is not None else collect_flag_specs(OPERATIONS)
    explicit = {}
    for name in specs:
        value = getattr(args, name, None)
        if value is not None:
            explicit[name] = value
    return explicit


def default_output(source, label):
    if source.lower().startswith(("http://", "https://")):
        stem = "output"
    else:
        stem = os.path.splitext(os.path.basename(source))[0]
    return f"{stem}_{label}.png"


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


def run_single(args, explicit):
    image = load_image(args.input)
    result, summary = ops.run_named(args.op, image, explicit, source=args.input)

    if summary and not args.quiet:
        print(summary)
    if result is None:
        return 0

    output = args.out or default_output(args.input, args.op)
    save_image(output, result)
    if not args.quiet:
        print(f"saved: {output}")

    if args.compare:
        comparison = utils.side_by_side(image, result, labels=("Input", args.op))
        compare_path = f"{os.path.splitext(output)[0]}_compare.png"
        save_image(compare_path, comparison)
        if not args.quiet:
            print(f"saved comparison: {compare_path}")

    if args.show:
        show_pair(image, result, args.op)
    return 0


def run_batch(args, explicit):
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
        result, summary = ops.run_named(args.op, image, explicit, source=path)

        if summary and not args.quiet:
            print(f"{name}: {summary}")
        if result is None:
            continue

        stem = os.path.splitext(name)[0]
        output = os.path.join(args.outdir, f"{stem}_{args.op}.png")
        save_image(output, result)
        if args.compare:
            comparison = utils.side_by_side(image, result, labels=("Input", args.op))
            compare_path = os.path.join(
                args.outdir, f"{stem}_{args.op}_compare.png"
            )
            save_image(compare_path, comparison)
        done += 1
        if not args.quiet:
            print(f"{name} -> {output}")

    if not args.quiet:
        print(f"done: {done} image(s)")
    return 0


def print_operations():
    width = max(len(name) for name in OPERATIONS)
    for name in sorted(OPERATIONS):
        print(f"  {name:<{width}}  {OPERATIONS[name].help}")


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

    explicit = explicit_values(args)
    try:
        if args.batch:
            return run_batch(args, explicit)
        return run_single(args, explicit)
    except (ImageLoadError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
