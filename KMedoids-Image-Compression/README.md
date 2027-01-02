# K-Medoids Image Compression & Color Segmentation Studio (PAM & CLARA)

An academic and production-ready implementation of **Image Compression (Color Quantization / Segmentation) using K-Medoids (PAM & CLARA)** built from scratch in pure Python/NumPy, based on **Chapter 8 (Slides 27–29 and Slide 37) of *"Data Mining: Concepts and Techniques"* by Jiawei Han, Jian Pei, and Hanghang Tong (Morgan Kaufmann)**.

<div align="center">
  <img src="assets/KMedoids-app.gif" alt="K-Medoids Image Compression Studio Demo" width="100%" style="border-radius: 10px; box-shadow: 0 4px 16px rgba(0,0,0,0.15);" />
</div>

---

## 🌟 Key Highlights

- **Pure NumPy K-Medoids Core (PAM + CLARA)**: No external clustering libraries (`scikit-learn`, `scikit-learn-extra`, `scipy`, or `cv2.kmeans`). Built with pure vectorized NumPy distance computations, K-Medoids++ seeding, exact intra-cluster medoid updates, and chunked full-image evaluation.
- **Guaranteed Real-Pixel Palette Fidelity**: Unlike K-Means (which invents synthetic arithmetic-mean centroids), every color in the compressed output image is a **genuine pixel sampled from the original image**.
- **Chapter 8, Slide 37 Benchmark Grid**: One-click 2×3 visual comparison reproducing **Original 24-bit RGB vs. 10, 8, 6, 4, and 2 real pixel colors**, paired with a live Chart.js PSNR & Compression Ratio curve and comparative metrics table.
- **Bilingual Interface (English & Persian / فارسی)**: Full two-way internationalization with `Vazirmatn` typography, native RTL layout support, `JetBrains Mono` numeric formatting, an RTL-safe LTR Before/After split comparison slider, and one-click language switching.
- **Modern FastAPI Web Studio**: Sleek glassmorphic Dark/Light studio UI with dynamic sample image discovery (`./sample_images/`), drag-and-drop custom image upload (JPG, PNG, WEBP), interactive Before/After split slider, clickable HEX medoid swatches, and PNG export.

---

## 📚 Theoretical Foundations

### 1. Why K-Medoids Instead of K-Means for Color Quantization?

In RGB image compression, each pixel is treated as a 3-dimensional data point:
$$x_i = (R_i, G_i, B_i) \in [0, 255]^3$$

**K-Means** represents each cluster by its arithmetic mean (centroid), which may not exist anywhere in the original image and is heavily pulled by outlier pixels (e.g., bright highlights or dark shadows). In contrast, **K-Medoids** selects an **actual object (pixel)** $m_k \in C_k$ as the cluster representative, minimizing the sum of dissimilarities to all other points in that cluster.

| Feature | K-Means (Centroids) | K-Medoids (PAM / CLARA) |
| :--- | :--- | :--- |
| **Cluster Representative** | Synthetic mean vector ($\mu_k$) | Actual image pixel (**medoid** $m_k$) |
| **Output Color Fidelity** | May introduce blended non-original colors | ✅ Guaranteed real pixels from source image |
| **Outlier Sensitivity** | High (squared deviations from mean) | Low (robust sum of dissimilarities) |
| **Distance Metric** | Tied to Euclidean ($L_2$) | Flexible: Euclidean ($L_2$), Manhattan ($L_1$), etc. |
| **Exact Time Complexity** | $O(t K n)$ | PAM: $O(K(n - K)^2)$ per iteration |
| **Scalability to Images** | Fast directly on full pixels | **CLARA** subsampling + chunked full scoring |

### 2. PAM (Partitioning Around Medoids) — Slide 28

Given a matrix $X \in \mathbb{R}^{n \times 3}$ of pixel vectors and target color count $K$:
1. **K-Medoids++ Initialization**: Select $K$ well-separated initial medoids probabilistically proportional to squared distance from the nearest already-chosen medoid.
2. **Assignment Step**: Assign each point $x_i$ to its closest medoid under distance metric $d(\cdot, \cdot) \in \{L_2, L_1\}$.
3. **Medoid Update Step**: For each cluster $C_k$, select the actual member point that minimizes total intra-cluster dissimilarity:
   $$m_k = \arg\min_{m \in C_k} \sum_{x_i \in C_k} d(x_i, m)$$
4. **Convergence**: Repeat steps 2–3 until the medoid set stabilizes or `max_iter` is reached.

### 3. CLARA (Clustering LARge Applications) — Slide 29

Because a typical $375 \times 500$ image contains $187{,}500$ pixels, running exact PAM directly is intractable under $O(K(n - K)^2)$. **CLARA** scales PAM cleanly to images:
1. Draw `n_samples` (default `5`) independent random subsamples of size `sample_size` (default `400` pixels).
2. Run pure NumPy **PAM** on each subsample to produce a candidate medoid set.
3. Evaluate every candidate medoid set on **all pixels of the full image** using chunked vectorized distance computations.
4. Keep the candidate medoid set yielding the lowest total distortion cost.

---

## 📐 Mathematical Formulation

### 1. Distance Metrics

For two RGB pixel vectors $x, y \in \mathbb{R}^3$:
- **Euclidean Distance ($L_2$)**:
  $$d_2(x, y) = \sqrt{\sum_{c=1}^{3} (x_c - y_c)^2}$$
- **Manhattan Distance ($L_1$)**:
  $$d_1(x, y) = \sum_{c=1}^{3} |x_c - y_c|$$

### 2. Image Distortion & Quality Metrics

Given an original image $I_{\text{orig}}$ and compressed image $I_{\text{comp}}$ of shape $(H, W, 3)$:
- **Mean Squared Error (MSE)**:
  $$\text{MSE} = \frac{1}{3 H W} \sum_{i=1}^{H} \sum_{j=1}^{W} \sum_{c=1}^{3} \Bigl(I_{\text{orig}}(i, j, c) - I_{\text{comp}}(i, j, c)\Bigr)^2$$
- **Peak Signal-to-Noise Ratio (PSNR in dB)**:
  $$\text{PSNR} = 10 \cdot \log_{10}\left(\frac{255^2}{\text{MSE}}\right)$$
  *(When $\text{MSE} = 0$, $\text{PSNR} = \infty\text{ dB}$.)*

### 3. Theoretical Compression Ratio & Bit-Depth

- **Original raw image**: $24\text{ bits/pixel}$ ($3\text{ channels} \times 8\text{ bits}$)
- **Quantized index**: $b = \max\bigl(1, \lceil \log_2 K \rceil\bigr)\text{ bits/pixel}$
- **Palette overhead**: $24 \cdot K\text{ bits}$

$$\text{CR} = \frac{24 \cdot H \cdot W}{b \cdot H \cdot W + 24 \cdot K}, \qquad \text{Saving (\%)} = \left(1 - \frac{1}{\text{CR}}\right) \times 100$$

---

## 🏗️ Directory Architecture

```text
KMedoids-Image-Compression/
├── app.py                      # FastAPI backend serving UI & REST API endpoints
├── requirements.txt            # Dependencies (fastapi, uvicorn, numpy, pillow, pytest, httpx)
├── README.md                   # Academic and technical documentation
├── demo.mp4                    # Source screen recording of the application
├── assets/
│   └── KMedoids-app.gif        # Animated demonstration banner
├── sample_images/
│   └── dandelion_ladybug.jpg   # Default sample image (plus any user-added images)
├── src/
│   ├── __init__.py             # Package exports
│   ├── image_io.py             # Pillow RGB loader, resizing, reconstruction & PNG/Base64 helpers
│   ├── kmedoids.py             # Pure NumPy PAM & CLARA clustering engine
│   └── metrics.py              # MSE, PSNR, theoretical compression ratio & palette stats
├── static/
│   ├── index.html              # Single-page studio UI (EN / FA bilingual markup)
│   ├── styles.css              # Glassmorphic Dark/Light CSS3 with RTL/LTR guards
│   └── app.js                  # Fetch API, Before/After slider, Slide 37 grid, Chart.js & i18n
└── tests/
    └── test_kmedoids.py        # Automated test suite (9 unit & API test cases)
```

---

## 🚀 Setup & Execution

### 1. Prerequisites
Python 3.10+ is recommended.

### 2. Installation
Navigate to the project directory and install dependencies:
```bash
cd KMedoids-Image-Compression
pip install -r requirements.txt
```

### 3. Running the FastAPI Web Studio
Start the development server:
```bash
uvicorn app:app --reload
```
Open your browser at `http://127.0.0.1:8000`.

### 4. Running Automated Tests
Run the full pytest suite:
```bash
pytest tests/test_kmedoids.py -v
```

---

## 🔌 REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive bilingual studio UI (`static/index.html`) |
| `GET` | `/api/samples` | Dynamically scans `./sample_images/` and returns metadata & thumbnail URLs |
| `GET` | `/api/samples/{filename}` | Safely serves a raw sample image (with path traversal protection) |
| `POST` | `/api/compress` | Compresses a sample or uploaded image for chosen `k`, `metric`, `sample_size`, `n_samples`, `random_seed` |
| `POST` | `/api/slide37-grid` | Runs K-Medoids across $K \in \{10, 8, 6, 4, 2\}$ and returns all images + comparative metrics |

---

## 🧪 Verification Walkthrough

### Slide 37 Benchmark on `dandelion_ladybug.jpg`

- **Image Resolution**: `375 × 500 × 3` (`187,500` pixels)
- **Parameters**: `metric = euclidean`, `sample_size = 400`, `n_samples = 5`, `random_seed = 42`

| Colors ($K$) | Index Bits/px | MSE | PSNR (dB) | Compression Ratio | Space Saved | Runtime |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | 4 bits | 317.43 | 23.11 dB | **6.00×** | 83.33% | 64.6 ms |
| **8** | 3 bits | 378.42 | 22.35 dB | **8.00×** | 87.50% | 49.2 ms |
| **6** | 3 bits | 610.40 | 20.27 dB | **8.00×** | 87.50% | 54.9 ms |
| **4** | 2 bits | 1002.41 | 18.12 dB | **12.00×** | 91.66% | 60.6 ms |
| **2** | 1 bit | 3224.59 | 13.05 dB | **23.99×** | 95.83% | 44.3 ms |

### Automated Test Suite
```text
pytest tests/test_kmedoids.py -v
============================== 9 passed in 1.34s ==============================
```
Covers:
- Pure PAM exact medoid guarantee (Euclidean $L_2$ and Manhattan $L_1$)
- CLARA multi-trial best-cost selection and scaling
- Image reconstruction color-count ($\le K$) and real-pixel invariants
- MSE, PSNR, theoretical compression ratio, and palette dominance accuracy
- FastAPI `/`, `/api/samples`, `/api/compress` (JSON & multipart upload), and `/api/slide37-grid` endpoints

---

## 📜 References

1. Han, J., Pei, J., & Tong, H. (2022). *Data Mining: Concepts and Techniques* (4th ed.). Morgan Kaufmann. Chapter 8: Cluster Analysis — Basic Concepts and Methods (Slides 27–29: K-Medoids, PAM & CLARA; Slide 37: Color Segmentation).
2. Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. John Wiley & Sons.
