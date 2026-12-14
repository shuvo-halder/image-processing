

# 🖼️ Image Processing Procedure (Step-by-Step)

This section explains the general steps followed in an image-processing workflow, regardless of the programming language or library.

---


# 📊 Image Processing Flowchart

```
               ┌────────────────────┐
               │   Start Program     │
               └─────────┬──────────┘
                         │
                         ▼
             ┌────────────────────────┐
             │ 1. Import Libraries     │
             └─────────┬──────────────┘
                       │
                       ▼
        ┌────────────────────────────┐
        │ 2. Load Input Image        │
        └──────────┬─────────────────┘
                   │
                   ▼
     ┌──────────────────────────────┐
     │ 3. Convert to Grayscale?     │
     │ (if required)                │
     └──────────┬───────────────────┘
                │
                ▼
    ┌───────────────────────────────┐
    │ 4. Pre-processing             │
    │ - Resize                      │
    │ - Noise Reduction (Blur)      │
    └──────────┬────────────────────┘
               │
               ▼
    ┌───────────────────────────────┐
    │ 5. Enhancement (Optional)     │
    │ - Sharpen                     │
    │ - Histogram Equalization      │
    └──────────┬────────────────────┘
               │
               ▼
   ┌────────────────────────────────┐
   │ 6. Image Processing / Analysis │
   │ - Edge Detection               │
   │ - Thresholding                 │
   │ - Contour Detection            │
   └──────────┬─────────────────────┘
              │
              ▼
     ┌──────────────────────────────┐
     │ 7. Post-processing (Optional)│
     │ - Dilation / Erosion         │
     │ - Smoothing                  │
     └──────────┬───────────────────┘
                │
                ▼
     ┌──────────────────────────────┐
     │ 8. Display Results           │
     └──────────┬───────────────────┘
                │
                ▼
     ┌──────────────────────────────┐
     │ 9. Save Output Image         │
     └──────────┬───────────────────┘
                │
                ▼
          ┌──────────────┐
          │     End       │
          └──────────────┘
```



## **1. Import Required Libraries**

Before processing images, load the required Python libraries such as:

* OpenCV (`cv2`)
* NumPy
* Pillow (optional)

```python
import cv2
import numpy as np
```

---

## **2. Load the Image**

Read the input image from the local directory or a URL.

```python
image = cv2.imread("image.jpg")
```

---

## **3. Convert the Image to a Suitable Format (Optional)**

Many operations need grayscale conversion:

```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
```

---

## **4. Pre-processing**

Prepare the image by applying filters or corrections.

### Common steps:

### **a. Resize Image**

```python
resized = cv2.resize(image, (400, 400))
```

### **b. Noise Reduction (Smoothing / Blurring)**

```python
blur = cv2.GaussianBlur(gray, (5, 5), 0)
```

---

## **5. Image Enhancement (Optional)**

Techniques to improve image quality:

### **a. Histogram Equalization**

```python
equalized = cv2.equalizeHist(gray)
```

### **b. Sharpening**

```python
kernel = np.array([[0, -1, 0],
                   [-1, 5,-1],
                   [0, -1, 0]])
sharpened = cv2.filter2D(image, -1, kernel)
```

---

## **6. Feature Extraction / Processing**

Perform operations to extract useful information.

### **a. Edge Detection (e.g., Canny)**

```python
edges = cv2.Canny(gray, 100, 200)
```

### **b. Thresholding**

```python
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
```

### **c. Contour Detection**

```python
contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
```

---

## **7. Post-processing (Optional)**

Refine the processed image.

### Examples:

* Dilation
* Erosion
* Closing
* Smoothing after detection

```python
kernel = np.ones((3,3), np.uint8)
dilated = cv2.dilate(thresh, kernel, iterations=1)
```

---

## **8. Display the Results**

Show the final or intermediate image:

```python
cv2.imshow("Output", edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

## **9. Save the Processed Image**

```python
cv2.imwrite("output.jpg", edges)
```

---

# 🛠️ Image Processing Tool (CLI + Colab)

All the steps above are wrapped into a small reusable toolkit, so the same
operations can be run from a terminal **or** from Google Colab using the
**same code**. The package has no GUI logic in the core: functions take an
image and return an image; front-ends handle loading, printing and saving.

## Project layout

```
improc/                 shared core — pure functions (no print/show/save)
  ops.py                central registry: Param/Op, run_operation, CLI flag specs
  cli.py                argparse CLI (flags generated from the registry)
  pipeline.py           multi-step chains: gray,blur(ksize=9),canny(low=80,high=160)
  presets.py            built-in + user pipeline presets (~/.improc_presets.json)
  apps.py               mini projects: scan, passport, face-blur, meme, ...
  video.py              frame extraction from video files
  ui.py                 optional Gradio front-end
  basics.py             info, grayscale, resize
  geometry.py           crop, rotate, flip, pad, perspective
  color.py              HSV, inRange, channel split, histogram
  compose.py            blend, bitwise, watermark, colour parsing
  noise.py              gaussian / salt-pepper / speckle noise
  filters.py            blur, median, bilateral, denoise, sharpen
  enhance.py            equalize, CLAHE, brightness/contrast, auto contrast
  edges.py              canny, sobel, laplacian, threshold, contours
  morph.py              dilate, erode, open, close
  features.py           Hough lines/circles, corners, template / ORB matching
  segment.py            k-means, GrabCut, watershed
  freq.py               FFT low-pass / high-pass filtering
  stitch.py             panorama stitching
  analysis.py           MSE/PSNR/SSIM, stats, EXIF, JPEG compression report
  ml.py                 optional ML ops with lazy imports
  utils.py              previews: side_by_side, contact_sheet
  io.py                 load (path / URL / bytes), save (unicode-safe)
app.py                  local CLI front-end
colab_demo.ipynb        core tour: registry, pipeline, widgets, batch
colab_ml.ipynb          face/QR/inpaint + optional OCR, YOLO, ONNX, rembg
colab_projects.ipynb    pipelines, presets and every mini project
tests/                  plain-assert suites + run_all.py
.github/workflows/      CI: every suite on Python 3.10 and 3.12
requirements.txt        core dependencies (numpy, OpenCV, matplotlib, Pillow)
requirements-ml.txt     optional ML extras (EasyOCR, rembg, Ultralytics, ONNX)
pyproject.toml          `pip install -e .` adds the `improc` console command
```

## Install

```bash
pip install -r requirements.txt

# optional: install the package and get an `improc` command
pip install -e .

# optional extras
pip install gradio                  # web UI
pip install -r requirements-ml.txt  # OCR / detection / classification / rembg
```

Python 3.9+ is supported; it runs on Windows, macOS and Linux. All heavy ML
packages are optional and imported lazily — the core toolkit only needs
NumPy, OpenCV and matplotlib.

## Local version (CLI)

```bash
python app.py "Fundamentals & Pixel Operations/image.jpg" --op info
python app.py image.jpg --op gray --out gray.png
python app.py image.jpg --op canny --low 80 --high 160 --show
python app.py image.jpg --op resize --width 400 --keep-aspect
python app.py image.jpg --op threshold --method adaptive
python app.py image.jpg --op contours --min-area 50 --compare
python app.py image.jpg --op hough-lines --out lines.png
python app.py --batch ./images --op gray --outdir ./out
python app.py --ops
```

`--op` runs one operation; `--ops` lists everything with a one-line
description. `--show` opens a before/after window and `--compare` saves a
side-by-side PNG next to the output.

### Pipelines

Any operation can be chained with `--pipeline`; parameters go inside
parentheses:

```bash
python app.py image.jpg --pipeline "gray,blur(ksize=9),canny(low=80,high=160)"
python app.py image.jpg --pipeline "resize(width=800),sharpen(amount=1.5),clahe"
python app.py image.jpg --pipeline 'perspective(points="30,30,590,20,600,390,40,400")'
```

Passing a normal flag such as `--low 60` still works: it is applied to every
step that declares that parameter. Steps that only report (`stats`,
`metrics`, `exif`) leave the image unchanged, so they can appear anywhere in
a chain.

### Presets

```bash
python app.py --list-presets
python app.py image.jpg --preset sketch
python app.py image.jpg --preset document --format jpg --out-quality 88
python app.py --save-preset my-look --pipeline "gray,equalize,sharpen(amount=2)"
python app.py image.jpg --preset my-look --out final.png
```

Built-in presets: `sketch`, `cartoon`, `document`, `sharpen`, `denoise`,
`vintage`, `invert-ish`. User presets are stored in
`~/.improc_presets.json` (override the path with the `IMPROC_PRESETS`
environment variable).

### Batch, reports, collage and output quality

```bash
python app.py --batch ./images --op gray --outdir ./out --jobs 4

python app.py --batch ./images \
  --pipeline "resize(scale=0.5),gray" --outdir ./out \
  --jobs 4 --report report.csv --collage --compare

python app.py image.jpg --preset sketch --format jpg --out-quality 85
```

* `--jobs N` — process the folder with N threads (order is preserved).
* `--report report.csv` — input, output, status, seconds and summary per file.
* `--collage` — saves `collage.png` (a labelled contact sheet) in `--outdir`.
* `--format` — `png`, `jpg`, `jpeg`, `webp`, `bmp`, `tif`, `tiff`.
* `--out-quality N` — JPEG/WebP quality (1–100).

A broken file in a batch is reported and skipped; the other images are still
processed and the exit code is 1 if anything failed.

### Video

```bash
python app.py --video clip.mp4 --op gray --outdir frames --every 5 --max-frames 20
python app.py --video clip.mp4 --pipeline "resize(width=640),blur(ksize=5)" \
  --outdir frames --report video.csv --collage
```

Frames are written as `clip_frame_00001.png` (or the chosen `--format`).
`--every` keeps one frame out of N and `--max-frames 0` means all frames.

### Web UI (optional)

```bash
pip install gradio
python app.py --ui
```

The Gradio app exposes an operation dropdown, a `key=value` parameter box and
an optional pipeline box. It uses the exact same registry as the CLI.

### Mini projects (`--app`)

| App | Input | What it does |
|---|---|---|
| `scan` | image | denoise + CLAHE + adaptive/Otsu threshold for document scans |
| `passport` | image | detect the face and crop an ID photo (`--photo-size 413x531`) |
| `face-blur` | image | hide faces with `--face-mode blur` / `pixelate` / `box` |
| `meme` | image | top/bottom captions, `--no-uppercase` to keep the case |
| `gallery` | folder | labelled contact sheet of every image (`--cols`, `--cell`) |
| `denoise-bench` | image | Gaussian vs median vs bilateral vs NL-means + PSNR |

```bash
python app.py --apps
python app.py photo.jpg --app scan --out scan.png
python app.py photo.jpg --app passport --photo-size 413x531 --ai-bg
python app.py photo.jpg --app face-blur --face-mode pixelate --blur-strength 32
python app.py photo.jpg --app meme --top-text "hello" --bottom-text "world"
python app.py ./photos --app gallery --cols 5 --cell 200 --out gallery.png
python app.py photo.jpg --app denoise-bench --out bench.png
```

`--app` also works with `--batch` (e.g. blur every face in a folder). `--ai-bg`
uses rembg when installed and silently keeps the background otherwise.

### Operations

`python app.py --ops` is the authoritative list. Highlights:

* **Basics** — `info`, `gray`, `resize`, `blur`, `median`, `denoise`,
  `sharpen`, `equalize`, `clahe`, `brightness`, `canny`, `sobel`,
  `threshold`, `contours`, `morph`
* **Geometry & colour** — `crop`, `rotate`, `flip`, `pad`, `perspective`,
  `hsv`, `inrange`, `split`, `histogram`
* **Compose & noise** — `blend`, `bitwise`, `watermark`, `noise`
* **Features & segmentation** — `hough-lines`, `hough-circles`, `corners`,
  `template-match`, `feature-match`, `kmeans`, `grabcut`, `watershed`, `fft`,
  `stitch`
* **Analysis** — `metrics`, `stats`, `contour-stats`, `exif`, `compress`,
  `compress-chart`
* **ML** — `face`, `qr`, `inpaint`, `ocr`, `remove-bg`, `detect`, `classify`,
  `superres`

### Optional ML extras

`face`, `qr` and `inpaint` work with the core requirements alone. The rest
need extra packages (all lazy — a helpful `pip install ...` error appears if
they are missing):

| Operation | Package |
|---|---|
| `ocr` | `easyocr` |
| `remove-bg` | `rembg` (falls back to GrabCut) |
| `detect` | `ultralytics` (YOLOv8) |
| `classify` | `onnxruntime` (MobileNetV2 ONNX) |
| `superres` | `opencv-contrib-python` (FSRCNN x2) |

```bash
pip install -r requirements-ml.txt
python app.py photo.jpg --op ocr --lang en,bn --out ocr.png
python app.py photo.jpg --op classify --top-k 5
```

Downloaded models are cached in `~/.cache/improc/` and reused.

## Colab version

| Notebook | Contents |
|---|---|
| `colab_demo.ipynb` | dependencies → clone repo → image upload → registry, widgets, batch |
| `colab_ml.ipynb` | built-in face/QR/inpainting, then optional OCR/rembg/YOLO/ONNX |
| `colab_projects.ipynb` | presets, scan, passport, meme, face-blur, gallery, benchmark |

Every notebook clones this repo (`REPO_URL` at the top) and imports `improc`,
so there is no duplicated logic. A zip-upload fallback cell handles networks
where `git clone` is blocked. The notebooks are plain nbformat 4 files and do
not need Jupyter at runtime — open them directly in Colab.

## Tests and CI

```bash
python tests/run_all.py
```

The runner executes each `tests/test_*.py` suite in its own process and
prints a one-line pass/fail summary. The suites use plain `assert`s and also
work with pytest (`pytest tests`). They cover the registry, every operation,
pipelines/presets, batch/video CLI behaviour, ML fallbacks and the mini
projects; tests that need optional packages skip themselves when the package
is absent. GitHub Actions runs the same command on Python 3.10 and 3.12 with
`MPLBACKEND=Agg` (see `.github/workflows/tests.yml`).

---
