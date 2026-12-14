"""Command-line front-end for the improc toolkit.

Every operation and parameter flag is generated from the central registry in
:mod:`improc.ops`, so new operations show up here automatically.
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from improc import apps, ops, pipeline, presets, utils, video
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

FORMATS = {
    "png": ".png",
    "jpg": ".jpg",
    "jpeg": ".jpeg",
    "webp": ".webp",
    "bmp": ".bmp",
    "tif": ".tif",
    "tiff": ".tiff",
}

EXAMPLES = """examples:
  python app.py photo.jpg --op info
  python app.py photo.jpg --op gray --out gray.png
  python app.py photo.jpg --op resize --width 400
  python app.py photo.jpg --op canny --low 80 --high 160 --show
  python app.py photo.jpg --pipeline "gray,blur(ksize=9),canny(low=80,high=160)"
  python app.py photo.jpg --preset sketch --format jpg --out-quality 85
  python app.py --list-presets
  python app.py --batch ./images --op gray --outdir ./out --jobs 4 --report report.csv --collage
  python app.py --video clip.mp4 --op gray --outdir frames --every 5 --max-frames 20
  python app.py photo.jpg --app face-blur --face-mode pixelate --out safe.png
  python app.py ./photos --app gallery --cols 5 --out gallery.png
  python app.py --apps
  python app.py --ui
  python app.py --ops
"""


class Job:
    """One operation or pipeline, ready to run on any image."""

    def __init__(
        self, op=None, explicit=None, pipeline_text=None, label=None, app=None
    ):
        self.op = op
        self.app = app
        self.explicit = dict(explicit or {})
        self.pipeline_text = pipeline_text
        self.label = label or (
            app or ("pipeline" if pipeline_text else op)
        )

    def run(self, image, source=None):
        """Return ``(result, summary, detail, seconds)``."""
        started = time.perf_counter()
        if self.app:
            result, summary = apps.run_app(self.app, image, self.explicit)
            summary = summary or ""
            return result, summary, summary, time.perf_counter() - started
        if self.pipeline_text:
            result, report = pipeline.run_pipeline(
                self.pipeline_text, image, source=source, overrides=self.explicit
            )
            seconds = time.perf_counter() - started
            summary = "pipeline: " + pipeline.describe_pipeline(self.pipeline_text)
            detail = "; ".join(
                f"{step['step']}: {step['summary']}"
                for step in report
                if step["summary"]
            )
            return result, summary, detail, seconds

        result, summary = ops.run_named(
            self.op, image, self.explicit, source=source
        )
        summary = summary or ""
        return result, summary, summary, time.perf_counter() - started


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
    parser.add_argument(
        "--video", metavar="FILE", help="process frames of a video file"
    )
    parser.add_argument("--ops", action="store_true", help="list operations and exit")
    parser.add_argument(
        "--op", help="operation to run, e.g. gray / canny (see --ops)"
    )
    parser.add_argument("--apps", action="store_true", help="list mini-project apps and exit")
    parser.add_argument(
        "--app", metavar="NAME", help="run a mini project, e.g. scan (see --apps)"
    )
    parser.add_argument(
        "--pipeline",
        metavar="STEPS",
        help='chain operations, e.g. "gray,blur(ksize=9),canny(low=80,high=160)"',
    )
    parser.add_argument(
        "--preset", metavar="NAME", help="run a named pipeline preset"
    )
    parser.add_argument(
        "--save-preset",
        metavar="NAME",
        help="save the --pipeline as a named preset and exit",
    )
    parser.add_argument(
        "--list-presets", action="store_true", help="list pipeline presets and exit"
    )
    parser.add_argument("--ui", action="store_true", help="launch the Gradio web UI")

    parser.add_argument("--out", help="output path (single image mode)")
    parser.add_argument("--outdir", help="output directory (batch / video mode)")
    parser.add_argument(
        "--format",
        metavar="EXT",
        help="output format: " + ", ".join(sorted(FORMATS)),
    )
    parser.add_argument(
        "--out-quality",
        type=int,
        metavar="N",
        help="quality 1-100 for JPEG / WebP output",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="number of parallel workers in batch mode (default 1)",
    )
    parser.add_argument(
        "--report", metavar="CSV", help="write a CSV report of processed files"
    )
    parser.add_argument(
        "--collage",
        action="store_true",
        help="save a contact sheet of results as collage.png in --outdir",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        metavar="N",
        help="in video mode process every Nth frame (default 1)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        metavar="N",
        help="in video mode stop after N frames (0 = all)",
    )
    parser.add_argument("--show", action="store_true", help="show a before/after window")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="also save a before/after comparison image",
    )
    parser.add_argument("--quiet", action="store_true", help="only print errors")

    specs = collect_flag_specs(OPERATIONS, apps.APPS)
    group = parser.add_argument_group("operation / app parameters")
    add_param_flags(group, specs)
    return parser


def explicit_values(args, specs=None):
    """Parameter values the user actually passed on the command line."""
    if specs is None:
        specs = collect_flag_specs(OPERATIONS, apps.APPS)
    explicit = {}
    for name in specs:
        value = getattr(args, name, None)
        if value is not None:
            explicit[name] = value
    return explicit


def format_extension(fmt):
    """Validate ``--format`` and return the extension (or ``None``)."""
    if not fmt:
        return None
    key = str(fmt).lower().lstrip(".")
    if key not in FORMATS:
        raise ValueError(
            f"unsupported format {fmt!r} (choose from {', '.join(sorted(FORMATS))})"
        )
    return FORMATS[key]


def apply_format(path, fmt):
    extension = format_extension(fmt)
    if not extension:
        return path
    return os.path.splitext(path)[0] + extension


def default_output(source, label, fmt=None):
    if source.lower().startswith(("http://", "https://")):
        stem = "output"
    else:
        stem = os.path.splitext(os.path.basename(source))[0]
    extension = format_extension(fmt) or ".png"
    return f"{stem}_{label}{extension}"


def write_report(path, rows):
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    fields = ("input", "output", "status", "seconds", "summary")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return path


def save_collage(outdir, images, labels):
    if not images:
        return None
    cols = 4 if len(images) > 4 else max(1, len(images))
    sheet = utils.contact_sheet(images, labels=labels, cols=cols)
    return save_image(os.path.join(outdir, "collage.png"), sheet)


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


def run_single(args, job):
    image = load_image(args.input)
    result, summary, detail, seconds = job.run(image, source=args.input)

    if summary and not args.quiet:
        print(summary)
        if detail and detail != summary and job.pipeline_text:
            print(f"  {detail}")
    if result is None:
        if args.report:
            saved = write_report(
                args.report,
                [
                    {
                        "input": args.input,
                        "output": "",
                        "status": "ok",
                        "seconds": f"{seconds:.3f}",
                        "summary": detail or summary,
                    }
                ],
            )
            if not args.quiet:
                print(f"report: {saved}")
        return 0

    output = args.out or default_output(args.input, job.label, args.format)
    output = apply_format(output, args.format)
    saved = save_image(output, result, quality=args.out_quality)
    if not args.quiet:
        print(f"saved: {saved}")

    if args.compare:
        comparison = utils.side_by_side(image, result, labels=("Input", job.label))
        compare_path = f"{os.path.splitext(saved)[0]}_compare.png"
        save_image(compare_path, comparison)
        if not args.quiet:
            print(f"saved comparison: {compare_path}")

    if args.report:
        report_path = write_report(
            args.report,
            [
                {
                    "input": args.input,
                    "output": saved,
                    "status": "ok",
                    "seconds": f"{seconds:.3f}",
                    "summary": detail or summary,
                }
            ],
        )
        if not args.quiet:
            print(f"report: {report_path}")

    if args.show:
        show_pair(image, result, job.label)
    return 0


def run_folder_app(args, explicit):
    if args.batch or args.video:
        raise ValueError("folder apps take a folder as the single input")
    if not os.path.isdir(args.input):
        raise ValueError(f"not a directory: {args.input}")
    started = time.perf_counter()
    result, summary = apps.run_folder_app(args.app, args.input, explicit)
    seconds = time.perf_counter() - started
    if summary and not args.quiet:
        print(summary)

    source = args.input.rstrip("/\\")
    output = args.out or default_output(source, args.app, args.format)
    output = apply_format(output, args.format)
    saved = save_image(output, result, quality=args.out_quality)
    if not args.quiet:
        print(f"saved: {saved}")

    if args.report:
        report_path = write_report(
            args.report,
            [
                {
                    "input": args.input,
                    "output": saved,
                    "status": "ok",
                    "seconds": f"{seconds:.3f}",
                    "summary": summary or "",
                }
            ],
        )
        if not args.quiet:
            print(f"report: {report_path}")
    return 0


def _process_batch_item(name, args, job):
    path = os.path.join(args.batch, name)
    started = time.perf_counter()
    row = {
        "input": path,
        "output": "",
        "status": "ok",
        "seconds": "",
        "summary": "",
    }
    result = None
    label = None
    try:
        image = load_image(path)
        result, summary, detail, seconds = job.run(image, source=path)
        row["summary"] = detail or summary
        row["seconds"] = f"{seconds:.3f}"
    except (ImageLoadError, ValueError) as exc:
        row["status"] = "error"
        row["summary"] = str(exc)
        row["seconds"] = f"{time.perf_counter() - started:.3f}"
        return row, None, None, None

    if result is None:
        return row, None, summary, None

    stem = os.path.splitext(name)[0]
    output = os.path.join(args.outdir, f"{stem}_{job.label}.png")
    output = apply_format(output, args.format)
    try:
        saved = save_image(output, result, quality=args.out_quality)
        row["output"] = saved
        if args.compare:
            comparison = utils.side_by_side(
                image, result, labels=("Input", job.label)
            )
            compare_path = os.path.join(
                os.path.splitext(saved)[0] + "_compare.png"
            )
            save_image(compare_path, comparison)
        return row, result, summary, saved
    except ImageLoadError as exc:
        row["status"] = "error"
        row["summary"] = str(exc)
        return row, None, summary, None


def run_batch(args, job):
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
    workers = max(1, min(int(args.jobs or 1), len(names)))

    if workers == 1:
        outcomes = [_process_batch_item(name, args, job) for name in names]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(
                pool.map(lambda name: _process_batch_item(name, args, job), names)
            )

    rows = []
    tiles = []
    labels = []
    done = 0
    failed = 0
    for name, (row, result, summary, saved) in zip(names, outcomes):
        rows.append(row)
        if row["status"] != "ok":
            failed += 1
            print(f"{name}: error: {row['summary']}", file=sys.stderr)
            continue
        if not args.quiet:
            if summary:
                print(f"{name}: {summary}")
            if saved:
                print(f"{name} -> {saved}")
        if result is not None:
            done += 1
            tiles.append(result)
            labels.append(name)

    if args.collage:
        collage = save_collage(args.outdir, tiles, labels)
        if collage and not args.quiet:
            print(f"collage: {collage}")

    if args.report:
        report_path = write_report(args.report, rows)
        if not args.quiet:
            print(f"report: {report_path}")

    if not args.quiet:
        print(f"done: {done} image(s)" + (f", {failed} failed" if failed else ""))
    return 1 if failed else 0


def run_video(args, job):
    if not args.outdir:
        raise ValueError("--outdir is required in video mode")
    if args.every < 1:
        raise ValueError("--every must be >= 1")
    if args.max_frames < 0:
        raise ValueError("--max-frames must be >= 0")

    info = video.probe(args.video)
    os.makedirs(args.outdir, exist_ok=True)
    extension = format_extension(args.format) or ".png"
    stem = os.path.splitext(os.path.basename(args.video))[0]

    rows = []
    tiles = []
    labels = []
    done = 0
    failed = 0
    first_summary = None

    for number, frame in video.iter_frames(
        args.video, every=args.every, max_frames=args.max_frames
    ):
        row = {
            "input": f"{args.video}#{number}",
            "output": "",
            "status": "ok",
            "seconds": "",
            "summary": "",
        }
        try:
            result, summary, detail, seconds = job.run(frame, source=args.video)
            row["summary"] = detail or summary
            row["seconds"] = f"{seconds:.3f}"
            if summary and first_summary is None:
                first_summary = summary
            if result is None:
                rows.append(row)
                continue
            output = os.path.join(
                args.outdir, f"{stem}_frame_{number:05d}{extension}"
            )
            saved = save_image(output, result, quality=args.out_quality)
            row["output"] = saved
            done += 1
            tiles.append(result)
            labels.append(f"frame {number}")
            if not args.quiet:
                print(f"frame {number} -> {saved}")
        except (ImageLoadError, ValueError) as exc:
            row["status"] = "error"
            row["summary"] = str(exc)
            failed += 1
            print(f"frame {number}: error: {exc}", file=sys.stderr)
        rows.append(row)

    if first_summary and not args.quiet:
        print(f"video: {info['frames']} frames, {info['fps']:.2f} fps")
        print(first_summary)
    if args.collage:
        collage = save_collage(args.outdir, tiles, labels)
        if collage and not args.quiet:
            print(f"collage: {collage}")
    if args.report:
        report_path = write_report(args.report, rows)
        if not args.quiet:
            print(f"report: {report_path}")
    if not args.quiet:
        print(f"done: {done} frame(s)" + (f", {failed} failed" if failed else ""))
    return 1 if failed else 0


def print_operations():
    width = max(len(name) for name in OPERATIONS)
    for name in sorted(OPERATIONS):
        print(f"  {name:<{width}}  {OPERATIONS[name].help}")


def print_apps():
    print(apps.format_apps())


def build_job(args, parser):
    explicit = explicit_values(args)
    if args.app:
        if args.op or args.pipeline or args.preset:
            parser.error("use only one of --op, --pipeline, --preset, --app")
        apps.get_app(args.app)
        return Job(app=args.app, explicit=explicit, label=args.app)
    if args.preset:
        if args.op or args.pipeline:
            parser.error("use only one of --op, --pipeline, --preset")
        text = presets.get_preset(args.preset)
        return Job(explicit=explicit, pipeline_text=text, label=args.preset)
    if args.pipeline:
        if args.op:
            parser.error("use only one of --op, --pipeline, --preset")
        pipeline.validate_pipeline(args.pipeline)
        return Job(explicit=explicit, pipeline_text=args.pipeline, label="pipeline")
    if args.op:
        return Job(op=args.op, explicit=explicit, label=args.op)
    parser.error(
        "--op, --pipeline, --preset or --app is required (run --ops / --apps)"
    )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ops:
        print_operations()
        return 0
    if args.apps:
        print_apps()
        return 0

    try:
        if args.ui:
            from improc import ui

            ui.launch()
            return 0
        if args.list_presets:
            print(presets.format_presets())
            return 0
        if args.save_preset:
            if not args.pipeline:
                parser.error("--save-preset needs --pipeline")
            presets.save_preset(args.save_preset, args.pipeline)
            print(f"saved preset {args.save_preset!r}")
            return 0

        modes = [bool(args.input), bool(args.batch), bool(args.video)]
        if sum(modes) != 1:
            parser.error(
                "give exactly one input: a file/URL, --batch DIR or --video FILE"
            )
        format_extension(args.format)
        if args.out_quality is not None and not 1 <= args.out_quality <= 100:
            parser.error("--out-quality must be between 1 and 100")

        if args.app and args.app in apps.APPS and apps.APPS[args.app].folder:
            if args.batch or args.video:
                parser.error("folder apps take a folder as the single input")
            return run_folder_app(args, explicit_values(args))

        job = build_job(args, parser)
        if args.batch:
            return run_batch(args, job)
        if args.video:
            return run_video(args, job)
        return run_single(args, job)
    except (ImageLoadError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
