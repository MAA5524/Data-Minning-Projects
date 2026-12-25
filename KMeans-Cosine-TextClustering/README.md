# Spherical K-Means (Cosine Similarity) Text Clustering Suite

An academic and production-ready implementation of **Spherical K-Means (K-Means with Cosine Similarity)** and **L2-Normalized TF-IDF** built completely from scratch in pure Python and `NumPy` (without `scikit-learn`), paired with a transparent multi-stage **Persian & English NLP preprocessing pipeline** and an interactive FastAPI + RTL web dashboard.

<div align="center">
  <img src="assets/demo.gif" alt="Spherical K-Means Cosine Text Clustering Demo" width="100%" style="border-radius: 10px; box-shadow: 0 4px 16px rgba(0,0,0,0.15);" />
</div>

---

## 🌟 Key Highlights

- **Pure Python / NumPy Core**: No `scikit-learn` `KMeans` or `TfidfVectorizer`. TF-IDF vectorization, Cosine K-Means++ seeding, $L_2$-normalized centroid updates, exact Cosine Silhouette Score, and 2D SVD projection are all implemented from scratch.
- **Transparent 4-Stage Persian & English NLP Pipeline**: Every document passes through Normalization, Noise/Punctuation Cleaning, ZWNJ-aware Tokenization with lightweight Persian suffix stripping, and Stopword Removal (160+ Persian + standard English stopwords). The complete step-by-step transformation trace is exposed in the **Preprocessing Inspector** tab.
- **Flexible Input Sources**:
  - Manual arbitrary text input (one document per line)
  - Built-in **24-document Persian News Demo Dataset** across 4 clear topics (*Economy, Sports, Technology, Health*)
  - File upload (`.txt` or `.csv`, supporting UTF-8 and Windows-1256)
  - Live async web scraping of public **Eitaa** (`eitaa.com/{channel}`) and **Bale** (`ble.ir/{channel}`) news channels
- **Executive RTL-Ready Web Dashboard**: FastAPI backend serving a custom HTML5 + CSS3 + Vanilla JavaScript frontend (no Streamlit) with `Vazirmatn` & `JetBrains Mono` typography, Dark/Light mode toggle, Chart.js 2D SVD scatter plots, Elbow/Silhouette dual-axis analysis, convergence curves, and CSV export.

---

## 📚 Theoretical Foundations

### 1. Why Spherical K-Means for Text Clustering?

Standard Euclidean K-Means compares document vectors by straight-line distance $\|x_i - x_j\|_2$, which is heavily biased by **document length**. Two news articles about the same topic—one short headline and one full paragraph—can appear far apart in Euclidean space.

By **$L_2$-normalizing** every TF-IDF document vector onto the unit hypersphere ($\|\hat{x}_i\|_2 = 1$), vector magnitude is removed and clustering depends purely on **directional (angular) similarity**:

$$\cos(\hat{x}_i, \hat{x}_j) = \frac{x_i \cdot x_j}{\|x_i\|_2 \, \|x_j\|_2} = \hat{x}_i \cdot \hat{x}_j$$

| Feature | Standard K-Means (Euclidean) | Spherical K-Means (Cosine) |
| :--- | :--- | :--- |
| **Vector Space** | Unbounded $\mathbb{R}^V$ | Unit Hypersphere $\mathbb{S}^{V-1}$ ($\|\hat{x}_i\|_2 = 1$) |
| **Similarity / Distance** | $\|x_i - \mu_k\|_2^2$ | $\hat{x}_i \cdot \mu_k$ (or $d = 1 - \hat{x}_i \cdot \mu_k$) |
| **Document Length Sensitivity** | High (favors similar lengths) | Invariant (depends on topic direction) |
| **Centroid Update** | Arithmetic mean | Sum of unit vectors, then $L_2$-normalized |
| **Best Suited For** | Dense low-dimensional data | Sparse high-dimensional TF-IDF text |

### 2. Multi-Stage NLP Preprocessing Pipeline (`src/nlp/`)

1. **Normalization (`normalizer.py`)**: Unicode NFKC normalization, Arabic-to-Persian character unification (`ي/ى → ی`, `ك → ک`, `ة/ۀ → ه`, `أ/إ → ا`, `ؤ → و`), diacritic stripping (`Mn` category), ZWNJ (`\u200c`) standardization, repeated character collapsing, and Latin lowercasing.
2. **Noise Cleaning (`cleaner.py`)**: Strips URLs, emails, `@mentions`, emojis/symbols, English/Persian/Arabic digits, and all punctuation while turning `#hashtag_words` into clean space-separated tokens.
3. **ZWNJ-Aware Tokenization & Stemming (`tokenizer.py`)**: Preserves compound Persian words containing `\u200c`, drops single-character tokens, and optionally strips common suffixes (`ها`, `های`, `هایی`, `تر`, `ترین`, `ام`, `ات`, `اش`) only when the remaining stem has length $\ge 3$ (protecting an exception set of common Persian roots).
4. **Stopword Removal (`stopwords.py`)**: Filters a self-contained dictionary of 160+ Persian stopwords alongside standard English stopwords.

---

## 📐 Mathematical Formulation

### 1. TF-IDF Vectorization & $L_2$ Normalization

Given a corpus of $N$ tokenized documents:
- **Term Frequency** (optional sublinear scaling):
  $$\text{TF}(t, d) = \begin{cases} 1 + \log(\text{count}(t, d)) & \text{if sublinear\_tf} = \text{True} \\ \text{count}(t, d) & \text{otherwise} \end{cases}$$
- **Smooth Inverse Document Frequency**:
  $$\text{IDF}(t) = \log\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
- **Unit-Length Normalization** (zero-norm safe):
  $$\hat{x}_i = \frac{x_i}{\|x_i\|_2}$$

### 2. Spherical K-Means Algorithm

1. **Cosine K-Means++ Initialization**: Pick the first centroid $\mu_1$ uniformly at random, then sample each subsequent centroid with probability proportional to its squared cosine distance from the nearest existing centroid:
   $$P(i) \propto \left(1 - \max_{c} (\hat{x}_i \cdot \mu_c)\right)^2$$
2. **Assignment Step**: Assign each document to the cluster maximizing cosine similarity:
   $$c_i = \arg\max_{k \in \{1, \dots, K\}} (\hat{x}_i \cdot \mu_k)$$
3. **Update Step**: Sum all unit vectors assigned to cluster $C_k$ and project back onto the unit hypersphere:
   $$\mu_k = \frac{\sum_{\hat{x}_i \in C_k} \hat{x}_i}{\left\|\sum_{\hat{x}_i \in C_k} \hat{x}_i\right\|_2}$$
4. **Empty Cluster Handling**: If any cluster becomes empty, re-initialize its centroid to the document with the lowest cosine similarity to its currently assigned centroid.
5. **Convergence & Restarts**: Repeat until centroid shift $< \text{tol}$ or labels stabilize; execute `n_init` restarts and retain the run with maximum total intra-cluster cosine similarity.

### 3. Evaluation Metrics & Visualization

- **Cosine Silhouette Score**: Computed exactly using $d(i, j) = 1 - (\hat{x}_i \cdot \hat{x}_j)$:
  $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$$
- **Auto-Labeling via Top Centroid Terms**: Selects the 6 highest-weight TF-IDF terms from each centroid vector $\mu_k$.
- **2D Projection**: Centers the document matrix and projects both documents and centroids onto the top 2 right singular vectors via `numpy.linalg.svd`.
- **Elbow & Silhouette Analysis**: Evaluates $K \in [2, \min(8, N - 1)]$ to help identify the optimal cluster count.

---

## 🏗️ Directory Architecture

```text
KMeans-Cosine-TextClustering/
├── app.py                      # FastAPI backend serving REST API and static dashboard
├── requirements.txt            # Python dependencies (fastapi, uvicorn, numpy, httpx, bs4, pytest)
├── README.md                   # Academic and technical documentation
├── assets/
│   ├── demo.mp4                # Video recording of the dashboard
│   └── demo.gif                # Optimized animated demonstration banner
├── src/
│   ├── __init__.py
│   ├── nlp/
│   │   ├── __init__.py         # TextPreprocessingPipeline orchestrator & trace dataclass
│   │   ├── normalizer.py       # Arabic->Persian unification, diacritics, ZWNJ normalization
│   │   ├── cleaner.py          # URL, email, @mention, emoji, digit, and punctuation cleaner
│   │   ├── tokenizer.py        # ZWNJ-aware tokenizer & lightweight Persian suffix stemmer
│   │   └── stopwords.py        # Self-contained 160+ Persian & English stopwords list
│   ├── scrapers/
│   │   ├── __init__.py
│   │   ├── eitaa.py            # Async httpx + BeautifulSoup scraper for eitaa.com/{channel}
│   │   └── bale.py             # Async httpx + BeautifulSoup scraper for ble.ir/{channel}
│   ├── sample_data.py          # Built-in 24-document Persian news demo dataset (4 topics)
│   ├── vectorizer.py           # Pure Python/NumPy TF-IDF + strict L2 normalization
│   ├── spherical_kmeans.py     # Pure NumPy Spherical K-Means (Cosine K-Means++)
│   └── evaluator.py            # Cosine Silhouette, Top Keywords, 2D SVD, and Elbow curve
├── static/
│   ├── index.html              # Modern RTL single-page clustering & NLP dashboard
│   ├── styles.css              # Custom CSS3 (Dark/Light mode, Vazirmatn + JetBrains Mono)
│   └── app.js                  # Fetch API, Chart.js visualizations, Preprocessing Inspector
└── tests/
    └── test_kmeans_cosine.py   # Pytest suite verifying NLP, TF-IDF, K-Means & FastAPI API
```

---

## 🚀 Setup & Execution

### 1. Prerequisites
Python 3.10+ is recommended.

### 2. Installation
```bash
cd KMeans-Cosine-TextClustering
pip install -r requirements.txt
```

### 3. Running the FastAPI Server
```bash
uvicorn app:app --reload
```
Open your browser at `http://127.0.0.1:8000`.

### 4. Running Automated Tests
```bash
pytest tests/test_kmeans_cosine.py -v
```

---

## 🧪 Verification Walkthrough

### Built-in 24-Document Persian News Dataset (`K = 4`, `min_df = 1`)
- **Token Reduction**: `448 → 335` tokens (`25.22%` noise/stopword reduction)
- **Vocabulary Size**: `208` terms
- **Cosine Silhouette Score**: `0.1545`
- **Avg Intra-Cluster Similarity**: `0.5514`
- **Topic Purity**: **24 / 24 (100%)** across all four ground-truth topics:

| Cluster | Count | Top 5 Centroid Keywords | Ground-Truth Topic |
| :---: | :---: | :--- | :--- |
| **1** | 6 | بیماری، سلامت، پیشگیری، بدن، بیماران | سلامت (Health) |
| **2** | 6 | بازار، تورم، قیمت، تهران، بورس | اقتصاد (Economy) |
| **3** | 6 | تیم، فوتبال، ملی، مسابقات، ایران | ورزش (Sports) |
| **4** | 6 | فناوری، هوش، مصنوعی، ابری، نرم‌افزار | فناوری (Technology) |

### Automated Test Suite
All 9 unit and API integration tests pass:
- Stage 1–4 Persian/English NLP preprocessing & trace structure
- Pure TF-IDF $L_2$ unit norm verification and empty-document safety
- Spherical K-Means unit-norm centroids, cluster separation, and Cosine Silhouette Score
- FastAPI `GET /api/sample` and `POST /api/cluster` endpoints

---

## 📜 References

1. Dhillon, I. S., & Modha, D. S. (2001). *Concept decompositions for large sparse text data using clustering*. Machine Learning, 42(1–2), 143–175.
2. Hornik, K., Feinerer, I., Kober, M., & Buchta, C. (2012). *Spherical k-means clustering*. Journal of Statistical Software, 50(10), 1–22.
3. Arthur, D., & Vassilvitskii, S. (2007). *k-means++: The advantages of careful seeding*. Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA), 1027–1035.
4. Han, J., Pei, J., & Kamber, M. (2011). *Data Mining: Concepts and Techniques* (3rd ed.). Morgan Kaufmann. Chapter 10: Cluster Analysis: Basic Concepts and Methods.
