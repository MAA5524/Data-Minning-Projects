# K-Medoids Image Compression Studio (PAM & CLARA)

A pure Python/NumPy implementation of **Color Quantization / Image Compression using K-Medoids (PAM & CLARA)** with a FastAPI backend and an interactive web dashboard, faithfully reproducing **Chapter 8 (Slides 27–29 and Slide 37)** of *Data Mining: Concepts and Techniques* (Han, Pei, Tong).

> **Zero external clustering libraries:** No `scikit-learn`, `scikit-learn-extra`, `scipy`, or `cv2.kmeans` is used anywhere in this project.

---

## Features

- **Pure NumPy PAM (Partitioning Around Medoids):**
  - Supports **Euclidean ($L_2$)** and **Manhattan ($L_1$)** distances.
  - **K-Medoids++ seeding** (probabilistic farthest-first initialization) for reliable convergence.
  - Exact intra-cluster medoid update guaranteeing every output color is a **real pixel from the original image**.
- **Scalable CLARA (Clustering LARge Applications):**
  - Draws `n_samples` random pixel subsamples of size `sample_size`.
  - Runs pure PAM on each subsample and evaluates candidate medoid sets across **all image pixels** using chunked vectorized distance computations.
  - Keeps the lowest-cost medoid set across trials.
- **Interactive FastAPI + Vanilla JS Studio:**
  - Dark/Light glassmorphic theme.
  - Dynamic sample image picker (`./sample_images/`, defaulting to `dandelion_ladybug.jpg`) + drag-and-drop custom image upload (JPG, PNG, WEBP).
  - **Before / After Split Comparison Slider** (drag or use arrow keys).
  - Extracted **Medoid Color Palette** with HEX, RGB, pixel share bar, click-to-copy HEX, and PNG download.
  - **Slide 37 Comparison Grid:** 2×3 benchmark reproducing *Original vs. 10, 8, 6, 4, 2 colors* with a live Chart.js PSNR & Compression Ratio curve and comparative table.

---

## Project Structure

```text
KMedoids-Image-Compression/
├── sample_images/
│   └── dandelion_ladybug.jpg   # Default sample image
├── src/
│   ├── __init__.py
│   ├── image_io.py             # Pillow RGB loader, safe resizing, reconstruction & Base64/PNG helpers
│   ├── kmedoids.py             # Pure NumPy PAM + CLARA engine
│   └── metrics.py              # MSE, PSNR (dB), theoretical compression ratio & palette stats
├── static/
│   ├── index.html              # Single-page studio UI
│   ├── styles.css              # Responsive Dark/Light CSS3 design
│   └── app.js                  # Fetch API, Before/After slider, Slide 37 grid & Chart.js
├── tests/
│   └── test_kmedoids.py        # Unit & API tests (PAM, CLARA, reconstruction, metrics, FastAPI)
├── app.py                      # FastAPI server & REST API
├── requirements.txt
└── README.md
```

---

## Why K-Medoids vs. K-Means for Color Segmentation?

| Aspect | K-Means | K-Medoids (PAM / CLARA) |
| :--- | :--- | :--- |
| **Cluster Representative** | Mean vector (centroid) — may not exist in the image | Actual data point (**medoid**) — always a real pixel |
| **Outlier Sensitivity** | Sensitive to extreme pixel values | Robust (minimizes sum of dissimilarities) |
| **Distance Metric** | Tied to Euclidean ($L_2$) | Flexible: Euclidean ($L_2$), Manhattan ($L_1$), etc. |
| **Time Complexity (exact)** | $O(t K n)$ | PAM: $O(K(n - K)^2)$ per iteration |
| **Scaling to Images** | Fast directly on pixels | **CLARA** subsampling + full-image scoring |

---

## Evaluation Metrics

- **Mean Squared Error (MSE)** across RGB channels:
  $$\text{MSE} = \frac{1}{3HW}\sum_{i,j,c}\bigl(I_{\text{orig}}(i,j,c) - I_{\text{comp}}(i,j,c)\bigr)^2$$
- **Peak Signal-to-Noise Ratio (PSNR in dB):**
  $$\text{PSNR} = 10 \cdot \log_{10}\left(\frac{255^2}{\text{MSE}}\right)$$
- **Theoretical Compression Ratio (Bit-Depth):**
  - Original raw image: $24\text{ bits/pixel}$ ($8 \times 3$ RGB channels).
  - Quantized image: $\lceil \log_2 K \rceil\text{ bits/pixel}$ index + $24K\text{ bits}$ palette overhead.
  $$\text{CR} = \frac{24 \cdot H \cdot W}{\lceil \log_2 K \rceil \cdot H \cdot W + 24K}$$

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Automated Tests

```bash
pytest tests/test_kmedoids.py -v
```

### 3. Launch the Web Server

```bash
uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## REST API Endpoints

- `GET /` — Serves the interactive studio UI (`static/index.html`).
- `GET /api/samples` — Lists all images in `./sample_images/` with dimensions and thumbnail URLs.
- `GET /api/samples/{filename}` — Serves a raw sample image safely.
- `POST /api/compress` — Accepts JSON or `multipart/form-data` (`sample_name` or uploaded `file`, `k`, `metric`, `sample_size`, `n_samples`, `random_seed`). Returns Base64 PNGs, palette, MSE, PSNR, compression ratio, and runtime.
- `POST /api/slide37-grid` — Runs K-Medoids for `K ∈ [10, 8, 6, 4, 2]` and returns the original image plus all 5 quantized images and metrics.
