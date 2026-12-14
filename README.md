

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
**same code**.

## Project layout

```
improc/                 shared core — pure functions (no print/show/save)
  basics.py             info, grayscale, resize
  filters.py            blur, median, bilateral, denoise, sharpen
  enhance.py            equalize, CLAHE, brightness/contrast, auto contrast
  edges.py              canny, sobel, laplacian, threshold, contours
  morph.py              dilate, erode, open, close
  utils.py              before/after side-by-side helper
  io.py                 load (path / URL / bytes), save (unicode-safe)
app.py                  local CLI front-end
colab_demo.ipynb        Colab notebook — imports the same improc package
tests/test_core.py      quick self-checks
requirements.txt
```

## Local version (CLI)

```bash
pip install -r requirements.txt

python app.py "Fundamentals & Pixel Operations/image.jpg" --op info
python app.py image.jpg --op gray --out gray.png
python app.py image.jpg --op canny --low 80 --high 160 --show
python app.py image.jpg --op resize --width 400 --keep-aspect
python app.py image.jpg --op threshold --method adaptive
python app.py image.jpg --op contours --min-area 50
python app.py --batch ./images --op gray --outdir ./out
python app.py --ops
```

| Option | Meaning |
|---|---|
| `--op` | operation to run (`--ops` lists them all) |
| `--out` | output path (default: `<name>_<op>.png`) |
| `--show` | show a before/after window (matplotlib) |
| `--batch DIR` + `--outdir DIR` | process every image in a folder |
| `--width` / `--height` / `--scale` | resize options |
| `--ksize` / `--sigma` | blur kernel and sigma |
| `--low` / `--high` | Canny thresholds |
| `--method` | `binary`, `otsu` or `adaptive` threshold |
| `--morph` / `--kernel` | `dilate`, `erode`, `open`, `close` |
| `--min-area` | ignore contours smaller than this |

## Colab version

1. Open `colab_demo.ipynb` in Google Colab.
2. Run the cells top to bottom — the notebook clones this repo and imports
   `improc`, so there is no duplicated logic.
3. Upload an image, pick an operation from the dropdown, drag the slider and
   download the result.

## Tests

```bash
python tests/test_core.py
```

---
