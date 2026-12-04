# Random Forest Classifier Built from Decision Stumps (`max_depth=1`)

A pure-Python implementation of **Random Forest** using **Decision Stumps** as base weak learners, paired with a **FastAPI** backend and an interactive **HTML5 / CSS3 / Vanilla JS** visual ensemble explorer.

---

## Core Machine Learning Mechanics (Zero `scikit-learn`)

1. **Decision Stump (`src/decision_stump.py`)**
   - Depth-1 decision tree supporting both **Gini Index** and **Shannon Entropy** impurity criteria.
   - **Numeric features:** Evaluates midpoints $\theta = \frac{v_i + v_{i+1}}{2}$ (or quantile thresholds when $>100$ unique values) and splits into $x_j \le \theta$ (Left) and $x_j > \theta$ (Right).
   - **Categorical features:** Multiway split across distinct category values with majority-class fallback for unseen categories.
   - Exports full root-to-leaf metadata (`to_dict()`) and per-sample decision traces (`predict_with_trace()`).

2. **Random Forest Ensemble (`src/random_forest.py`)**
   - **Bootstrap Aggregation (Bagging):** Draws $N$ samples with replacement for each stump $t \in \{1, \dots, T\}$.
   - **Out-of-Bag (OOB) Estimation:** Evaluates each training sample exclusively on the stumps where it was omitted from the bootstrap draw (~36.8% per tree).
   - **Random Feature Subspace:** Samples $m$ candidate features without replacement (`sqrt`, `log2`, or fraction) at each stump to decorrelate the ensemble.
   - **Feature Importance:** Aggregates normalized weighted impurity gain across all stumps in the forest (summing to 100%).
   - **Majority Voting with Trace:** Returns ensemble class, vote counts, confidence percentages, and every stump's individual decision path (`predict_with_votes()`).

3. **Smart Dataset Loader (`src/loader.py`) & Evaluator (`src/evaluator.py`)**
   - Automatically drops `id` and `Unnamed:*` / empty trailing columns (e.g., in `breast_cancer.csv`), infers numeric vs. categorical columns, and performs stratified train/test splitting.
   - Computes Train/Test/OOB accuracy, Confusion Matrix, and per-class + macro Precision, Recall, and F1-Score.

---

## Included Datasets

- `datasets/breast_cancer.csv`: Breast Cancer Wisconsin (Diagnostic) — 568 data rows, 30 continuous numeric features, binary target `diagnosis` (`M` / `B`).
- `datasets/heart_disease.csv`: Heart Disease Clinical Dataset — 1,025 rows, 13 clinical features, binary `target` (`0` / `1`).
- Also supports uploading any custom `.csv` file with mixed numeric/categorical columns and selectable target column.

---

## Project Structure

```text
RandomForest-Stump/
├── datasets/
│   ├── breast_cancer.csv
│   └── heart_disease.csv
├── src/
│   ├── __init__.py
│   ├── loader.py
│   ├── decision_stump.py
│   ├── random_forest.py
│   └── evaluator.py
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/
│   └── test_random_forest.py
├── app.py
├── requirements.txt
└── README.md
```

---

## Running Locally

Install dependencies (if not already in your virtual environment):

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000` in your browser.

---

## Running Tests

```bash
pytest tests/test_random_forest.py -v
```
