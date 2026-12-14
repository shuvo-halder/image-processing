"""Checks for Phase 4: pipelines, presets, batch UX, video, UI helper, packaging."""

import contextlib
import csv
import importlib.util
import io
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import run_tests

from improc import cli, ops, pipeline, presets, ui, utils, video
from improc.io import load_image, save_image


def sample_image():
    image = np.full((60, 80, 3), 40, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (50, 40), (255, 255, 255), -1)
    return image


def silent_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def test_pipeline_parse():
    steps = pipeline.parse_pipeline(
        " gray , blur( ksize=9 , sigma=2 ) , canny(low=80, high=160) "
    )
    assert [name for name, _ in steps] == ["gray", "blur", "canny"]
    assert steps[1][1] == {"ksize": "9", "sigma": "2"}
    assert steps[2][1] == {"low": "80", "high": "160"}

    quoted = pipeline.parse_pipeline(
        'perspective(points="2,2,38,2,38,38,2,38", width=20)'
    )
    assert quoted[0][0] == "perspective"
    assert quoted[0][1]["points"] == "2,2,38,2,38,38,2,38"
    assert quoted[0][1]["width"] == "20"

    assert pipeline.parse_kwargs("ksize=5,text='a,b=c'") == {
        "ksize": "5",
        "text": "a,b=c",
    }
    assert pipeline.parse_kwargs("") == {}
    assert pipeline.parse_kwargs(None) == {}

    for bad in ("", "   ", "gray(ksize=1", "gray)", "gray(", "blur('oops)"):
        try:
            pipeline.parse_pipeline(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_pipeline({bad!r}) should raise")
    try:
        pipeline.parse_kwargs("justaword")
    except ValueError:
        pass
    else:
        raise AssertionError("parameter without '=' should raise")


def test_pipeline_validate():
    assert len(pipeline.validate_pipeline("gray,blur(ksize=3)")) == 2
    for name, text in presets.BUILTIN_PRESETS.items():
        pipeline.validate_pipeline(text)
        assert pipeline.describe_pipeline(text)
        assert pipeline.pipeline_names(text)

    for bad in ("nope", "blur(nope=3)", "crop()", "crop"):
        try:
            pipeline.validate_pipeline(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_pipeline({bad!r}) should raise")


def test_pipeline_run():
    image = sample_image()
    result, report = pipeline.run_pipeline("gray,blur(ksize=3)", image)
    assert result.ndim == 2 and result.shape == image.shape[:2]
    assert [step["step"] for step in report] == ["gray", "blur"]
    assert all(set(step) == {"step", "summary", "seconds"} for step in report)
    assert all(step["seconds"] >= 0 for step in report)

    # report-only steps leave the image unchanged so the chain continues
    result, report = pipeline.run_pipeline("stats,gray", image)
    assert result.ndim == 2 and len(report) == 2
    assert "mean" in report[0]["summary"]

    # CLI-style overrides apply to steps declaring that parameter
    first, _ = pipeline.run_pipeline("blur(ksize=3)", image)
    second, _ = pipeline.run_pipeline("blur(ksize=3)", image, overrides={"ksize": 9})
    expected = ops.run_op("blur", image, ksize=9)
    assert np.array_equal(second, expected)
    assert not np.array_equal(first, second)

    try:
        pipeline.run_pipeline("blur(ksize=3),nope", image)
    except ValueError as exc:
        assert "unknown operation" in str(exc)
    else:
        raise AssertionError("unknown pipeline op should raise")

    try:
        pipeline.run_pipeline("crop(x=0)", image)
    except ValueError as exc:
        assert "crop" in str(exc) and "width" in str(exc)
    else:
        raise AssertionError("missing required param should raise")


def test_presets():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "presets.json")
        assert presets.get_preset("sketch", path) == presets.BUILTIN_PRESETS["sketch"]

        presets.save_preset("mine", "gray,blur(ksize=3)", path)
        assert presets.get_preset("mine", path) == "gray,blur(ksize=3)"
        loaded = presets.load_presets(path)
        assert "sketch" in loaded and loaded["mine"] == "gray,blur(ksize=3)"
        text = presets.format_presets(loaded)
        assert "[user]" in text and "[built-in]" in text and "mine" in text

        # built-in presets cannot be shadowed by a broken user copy of itself
        presets.save_preset("sketch", "gray", path)
        assert presets.get_preset("sketch", path) == "gray"

        for bad_pipeline in ("", "nope", "blur(ksize=2"):
            try:
                presets.save_preset("bad", bad_pipeline, path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"bad preset {bad_pipeline!r} should raise")

        for bad_name in ("", "a,b", "a(b)", "a=b"):
            try:
                presets.save_preset(bad_name, "gray", path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"bad preset name {bad_name!r} should raise")

        try:
            presets.get_preset("missing", path)
        except ValueError as exc:
            assert "available" in str(exc)
        else:
            raise AssertionError("unknown preset should raise")


def test_save_quality():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (100, 120, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        low = save_image(os.path.join(folder, "low.jpg"), image, quality=10)
        high = save_image(os.path.join(folder, "high.jpg"), image, quality=95)
        assert os.path.getsize(low) < os.path.getsize(high)
        webp = save_image(os.path.join(folder, "out.webp"), image, quality=50)
        assert load_image(webp).shape == image.shape
        png = save_image(os.path.join(folder, "out"), image, quality=10)
        assert png.endswith(".png") and load_image(png).shape == image.shape

        four = np.dstack([image, np.full(image.shape[:2], 255, np.uint8)])
        png = save_image(os.path.join(folder, "alpha.png"), four)
        assert load_image(png).shape == four.shape


def test_contact_sheet():
    images = [sample_image() for _ in range(5)]
    sheet = utils.contact_sheet(images, labels=[f"img {i}" for i in range(5)], cols=3, cell=100)
    assert sheet.ndim == 3
    assert sheet.shape[1] == 3 * 100 + 2 * 10
    assert sheet.shape[0] == 2 * (100 + 28) + 10
    plain = utils.contact_sheet([sample_image()], cell=100)
    assert plain.shape == (100, 100, 3)
    try:
        utils.contact_sheet([])
    except ValueError:
        pass
    else:
        raise AssertionError("empty contact sheet should raise")


def make_video(path, frames=8, size=(64, 48)):
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, size
    )
    if not writer.isOpened():
        return False
    for index in range(frames):
        frame = np.full((size[1], size[0], 3), 30 + index * 20, dtype=np.uint8)
        cv2.circle(frame, (10 + index * 5, 24), 8, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return True


def test_video_frames():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clip.avi")
        if not make_video(path):
            return  # no video codec available in this OpenCV build

        info = video.probe(path)
        assert info["frames"] >= 8 and info["width"] == 64 and info["height"] == 48
        assert info["fps"] > 0

        frames = list(video.iter_frames(path))
        assert len(frames) >= 8
        assert frames[0][0] == 1 and frames[0][1].shape == (48, 64, 3)

        stepped = list(video.iter_frames(path, every=2))
        assert [number for number, _ in stepped] == [1, 3, 5, 7]
        limited = list(video.iter_frames(path, every=2, max_frames=2))
        assert [number for number, _ in limited] == [1, 3]

        for bad in (0, -1):
            try:
                list(video.iter_frames(path, every=bad))
            except ValueError:
                pass
            else:
                raise AssertionError("invalid every should raise")
        try:
            list(video.iter_frames(path, max_frames=-1))
        except ValueError:
            pass
        else:
            raise AssertionError("negative max_frames should raise")
        try:
            video.probe(os.path.join(folder, "missing.mp4"))
        except ValueError:
            pass
        else:
            raise AssertionError("missing video should raise")


def test_ui_execute():
    image = sample_image()
    result, summary = ui.execute(image, "gray", "", "")
    assert result.ndim == 2 and result.shape == image.shape[:2]

    result, summary = ui.execute(image, "resize", "width=20", "")
    assert result.shape[:2] == (15, 20)

    result, summary = ui.execute(image, "gray", "", "gray,blur(ksize=3)")
    assert result.ndim == 2 and "blur" in summary

    try:
        ui.execute(image, None, "", "")
    except ValueError:
        pass
    else:
        raise AssertionError("no operation and no pipeline should raise")

    if importlib.util.find_spec("gradio") is None:
        try:
            ui.build_ui()
        except ValueError as exc:
            assert "gradio" in str(exc)
        else:
            raise AssertionError("build_ui should ask for gradio")


def test_cli_pipeline_preset_and_report():
    image = sample_image()
    with tempfile.TemporaryDirectory() as folder:
        source = save_image(os.path.join(folder, "in.png"), image)
        old = os.environ.get("IMPROC_PRESETS")
        os.environ["IMPROC_PRESETS"] = os.path.join(folder, "presets.json")
        try:
            out = os.path.join(folder, "chain.jpg")
            report = os.path.join(folder, "report.csv")
            code, stdout, stderr = silent_main(
                [
                    source,
                    "--pipeline",
                    "gray,blur(ksize=3)",
                    "--out",
                    out,
                    "--format",
                    "jpg",
                    "--out-quality",
                    "60",
                    "--report",
                    report,
                ]
            )
            assert code == 0, stderr
            assert "pipeline: gray -> blur" in stdout
            assert os.path.isfile(out)
            assert load_image(out).ndim == 2
            with open(report, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == 1 and rows[0]["status"] == "ok"

            code, stdout, _ = silent_main(
                ["--save-preset", "quick", "--pipeline", "flip(direction=both)"]
            )
            assert code == 0 and "quick" in stdout
            code, stdout, _ = silent_main(["--list-presets"])
            assert code == 0 and "quick" in stdout and "sketch" in stdout

            preset_out = os.path.join(folder, "preset.png")
            code, _, stderr = silent_main(
                [source, "--preset", "quick", "--out", preset_out]
            )
            assert code == 0, stderr
            assert np.array_equal(
                load_image(preset_out), ops.run_op("flip", image, direction="both")
            )

            code, _, stderr = silent_main([source, "--preset", "missing"])
            assert code == 1 and "unknown preset" in stderr

            code, _, stderr = silent_main(
                [source, "--op", "gray", "--out", os.path.join(folder, "x"), "--format", "gif"]
            )
            assert code == 1 and "unsupported format" in stderr
        finally:
            if old is None:
                os.environ.pop("IMPROC_PRESETS", None)
            else:
                os.environ["IMPROC_PRESETS"] = old


def test_cli_batch_jobs_collage():
    with tempfile.TemporaryDirectory() as folder:
        batch = os.path.join(folder, "batch")
        os.makedirs(batch)
        image = sample_image()
        save_image(os.path.join(batch, "one.png"), image)
        save_image(os.path.join(batch, "two.png"), image)
        with open(os.path.join(batch, "broken.jpg"), "wb") as handle:
            handle.write(b"not an image")

        outdir = os.path.join(folder, "out")
        report = os.path.join(folder, "report.csv")
        code, stdout, stderr = silent_main(
            [
                "--batch",
                batch,
                "--pipeline",
                "resize(scale=0.5),gray",
                "--outdir",
                outdir,
                "--jobs",
                "2",
                "--report",
                report,
                "--collage",
                "--quiet",
            ]
        )
        assert code == 1  # the broken file failed, others still processed
        assert "broken.jpg" in stderr
        assert os.path.isfile(os.path.join(outdir, "one_pipeline.png"))
        assert os.path.isfile(os.path.join(outdir, "two_pipeline.png"))
        assert os.path.isfile(os.path.join(outdir, "collage.png"))
        assert load_image(os.path.join(outdir, "one_pipeline.png")).shape == (30, 40)

        with open(report, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 3
        status = {os.path.basename(row["input"]): row["status"] for row in rows}
        assert status == {"broken.jpg": "error", "one.png": "ok", "two.png": "ok"}

        # all-good batch returns 0, compare files and format work
        os.remove(os.path.join(batch, "broken.jpg"))
        out2 = os.path.join(folder, "out2")
        code, _, stderr = silent_main(
            [
                "--batch",
                batch,
                "--op",
                "flip",
                "--outdir",
                out2,
                "--format",
                "jpg",
                "--compare",
                "--jobs",
                "2",
                "--quiet",
            ]
        )
        assert code == 0, stderr
        assert os.path.isfile(os.path.join(out2, "one_flip.jpg"))
        assert os.path.isfile(os.path.join(out2, "one_flip_compare.png"))

        code, _, stderr = silent_main(["--batch", batch, "--op", "gray"])
        assert code == 1 and "--outdir" in stderr

        code, _, stderr = silent_main(
            [os.path.join(batch, "one.png"), "--op", "not-an-op"]
        )
        assert code == 1 and "unknown operation" in stderr


def test_cli_video():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clip.avi")
        if not make_video(path, frames=8):
            return
        outdir = os.path.join(folder, "frames")
        report = os.path.join(folder, "video.csv")
        code, stdout, stderr = silent_main(
            [
                "--video",
                path,
                "--op",
                "gray",
                "--outdir",
                outdir,
                "--every",
                "2",
                "--max-frames",
                "3",
                "--collage",
                "--report",
                report,
            ]
        )
        assert code == 0, stderr
        names = sorted(os.listdir(outdir))
        assert names == [
            "clip_frame_00001.png",
            "clip_frame_00003.png",
            "clip_frame_00005.png",
            "collage.png",
        ], names
        assert load_image(os.path.join(outdir, "clip_frame_00001.png")).ndim == 2
        with open(report, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 3
        assert all(row["status"] == "ok" for row in rows)

        code, _, stderr = silent_main(["--video", path, "--op", "gray"])
        assert code == 1 and "--outdir" in stderr


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))
