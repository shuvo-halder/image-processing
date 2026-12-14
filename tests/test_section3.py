"""Checks for Phase 5: mini-project apps and their CLI integration."""

import contextlib
import io
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import run_tests

from improc import apps, cli, ops
from improc.io import load_image, save_image


def sample_image():
    image = np.full((120, 100, 3), 60, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (80, 90), (220, 220, 220), -1)
    return image


def silent_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(argv)
        except SystemExit as exc:  # argparse errors
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def test_registry():
    assert set(apps.APPS) == {
        "scan",
        "passport",
        "face-blur",
        "meme",
        "gallery",
        "denoise-bench",
    }
    assert apps.APPS["gallery"].folder
    assert not apps.APPS["scan"].folder
    for name, app in apps.APPS.items():
        assert app.name == name
        assert app.help
        for param in app.params:
            assert param.kind in ops.KINDS
    text = apps.format_apps()
    assert all(name in text for name in apps.APPS)
    assert "(folder)" in text

    # the CLI merges op and app parameters into one argparse set
    specs = ops.collect_flag_specs(ops.OPERATIONS, apps.APPS)
    for app in apps.APPS.values():
        for param in app.params:
            assert param.name in specs


def test_scan():
    image = sample_image()
    for mode in ("adaptive", "otsu"):
        result, summary = apps.run_app("scan", image, {"threshold_mode": mode})
        assert result.ndim == 2 and result.shape == image.shape[:2]
        assert "scan ready" in summary and mode in summary
    try:
        apps.run_app("scan", image, {"threshold_mode": "nope"})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid threshold mode should raise")


def test_passport():
    image = sample_image()
    result, summary = apps.run_app("passport", image)
    assert result.shape == (531, 413, 3)
    assert "413x531" in summary

    small, _ = apps.run_app(
        "passport", image, {"photo_size": "100x120", "bg_color": "blue"}
    )
    assert small.shape == (120, 100, 3)

    for bad in ("100", "100x", "0x10", "axb"):
        try:
            apps.parse_size(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_size({bad!r}) should raise")

    try:
        apps.run_app("passport", image, {"bg_color": "not-a-colour"})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid background colour should raise")


def test_face_blur():
    image = sample_image()
    for mode in ("blur", "pixelate", "box"):
        result, summary = apps.run_app(
            "face-blur", image, {"face_mode": mode, "blur_strength": 20}
        )
        assert result.shape == image.shape
        assert mode in summary
    # even strength is made odd internally, so it still runs
    apps.run_app("face-blur", image, {"blur_strength": 20})


def test_meme():
    image = sample_image()
    plain, _ = apps.run_app("meme", image, {"uppercase": False})
    assert np.array_equal(plain, image)
    caption, _ = apps.run_app(
        "meme", image, {"top_text": "hello", "bottom_text": "world", "uppercase": True}
    )
    assert caption.shape == image.shape
    assert not np.array_equal(caption, image)
    lower, _ = apps.run_app("meme", image, {"top_text": "hello", "uppercase": False})
    upper, _ = apps.run_app("meme", image, {"top_text": "hello", "uppercase": True})
    assert not np.array_equal(lower, upper)


def test_denoise_bench():
    image = sample_image()
    result, summary = apps.run_app("denoise-bench", image, {"denoise_strength": 5})
    assert result.ndim == 3
    assert result.shape[1] > image.shape[1]  # five panels side by side
    for name in ("original", "gaussian", "median", "bilateral", "nlmeans"):
        assert name in summary


def test_gallery():
    with tempfile.TemporaryDirectory() as folder:
        save_image(os.path.join(folder, "one.png"), sample_image())
        save_image(os.path.join(folder, "two.png"), sample_image())
        with open(os.path.join(folder, "broken.jpg"), "wb") as handle:
            handle.write(b"not an image")

        sheet, summary = apps.run_folder_app("gallery", folder, {"cols": 2, "cell": 100})
        assert sheet.ndim == 3 and sheet.shape[1] > 100
        assert "2 image(s)" in summary and "1 unreadable" in summary

        empty = os.path.join(folder, "empty")
        os.makedirs(empty)
        try:
            apps.run_folder_app("gallery", empty)
        except ValueError as exc:
            assert "no images" in str(exc)
        else:
            raise AssertionError("empty gallery should raise")

        try:
            apps.run_folder_app("gallery", os.path.join(folder, "missing"))
        except ValueError:
            pass
        else:
            raise AssertionError("missing folder should raise")

        try:
            apps.run_app("gallery", sample_image())
        except ValueError as exc:
            assert "folder" in str(exc)
        else:
            raise AssertionError("gallery on an image should raise")

        try:
            apps.run_folder_app("scan", folder)
        except ValueError as exc:
            assert "single image" in str(exc)
        else:
            raise AssertionError("folder app misuse should raise")

        try:
            apps.get_app("missing")
        except ValueError as exc:
            assert "unknown app" in str(exc)
        else:
            raise AssertionError("unknown app should raise")


def test_cli_apps():
    image = sample_image()
    with tempfile.TemporaryDirectory() as folder:
        source = save_image(os.path.join(folder, "in.png"), image)

        code, stdout, _ = silent_main(["--apps"])
        assert code == 0 and "face-blur" in stdout and "gallery" in stdout

        out = os.path.join(folder, "scan.png")
        code, stdout, stderr = silent_main([source, "--app", "scan", "--out", out])
        assert code == 0, stderr
        assert "scan ready" in stdout and load_image(out).ndim == 2

        out = os.path.join(folder, "meme.jpg")
        code, _, stderr = silent_main(
            [
                source,
                "--app",
                "meme",
                "--top-text",
                "demo",
                "--bottom-text",
                "caption",
                "--out",
                out,
                "--format",
                "jpg",
                "--out-quality",
                "70",
            ]
        )
        assert code == 0, stderr
        assert load_image(out).shape == image.shape

        out = os.path.join(folder, "id.png")
        code, _, stderr = silent_main(
            [source, "--app", "passport", "--photo-size", "90x120", "--out", out]
        )
        assert code == 0, stderr
        assert load_image(out).shape == (120, 90, 3)

        pictures = os.path.join(folder, "pics")
        os.makedirs(pictures)
        save_image(os.path.join(pictures, "a.png"), image)
        save_image(os.path.join(pictures, "b.png"), image)
        out = os.path.join(folder, "gallery.png")
        code, stdout, stderr = silent_main(
            [pictures, "--app", "gallery", "--cols", "2", "--cell", "80", "--out", out]
        )
        assert code == 0, stderr
        assert "gallery: 2 image(s)" in stdout and load_image(out).ndim == 3

        # batch mode works with image apps
        outdir = os.path.join(folder, "blurred")
        code, _, stderr = silent_main(
            [
                "--batch",
                pictures,
                "--app",
                "face-blur",
                "--outdir",
                outdir,
                "--quiet",
            ]
        )
        assert code == 0, stderr
        assert sorted(os.listdir(outdir)) == ["a_face-blur.png", "b_face-blur.png"]

        code, _, stderr = silent_main([source, "--app", "missing"])
        assert code == 1 and "unknown app" in stderr

        code, _, stderr = silent_main([source, "--app", "scan", "--op", "gray"])
        assert code == 2 and "only one" in stderr

        code, _, stderr = silent_main(
            [pictures, "--app", "gallery", "--batch", pictures]
        )
        assert code == 2
        code, _, stderr = silent_main([source, "--app", "gallery"])
        assert code == 1 and "not a directory" in stderr


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))
