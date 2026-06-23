# Data Classification Using AI — KNN Classifier

A complete supervised machine learning pipeline that classifies iris flowers into species using the K-Nearest Neighbors algorithm — built with scikit-learn and displayed entirely in the terminal.

**DecodeLabs | Artificial Intelligence | Project 2 | Batch 2026**

---

## What This Is

This project trains a **K-Nearest Neighbors (KNN)** classifier on the classic **Iris dataset** to predict flower species from four physical measurements. It walks through the full machine learning workflow — loading data, scaling features, splitting into train/test sets, tuning hyperparameters, training, and evaluating — with every step printed clearly to the terminal in color-coded output.

Unlike Project 1's rule-based chatbot, this is **real machine learning**: the model learns patterns from data instead of following hardcoded if-else rules.

---

## How It Works

The pipeline follows the same **IPO Model** (Input → Process → Output) used throughout DecodeLabs projects, expanded into 6 phases:

```
┌─────────┐   ┌────────┐   ┌───────┐   ┌──────┐   ┌───────┐   ┌──────────┐
│  LOAD   │──▶│ SCALE  │──▶│ SPLIT │──▶│ TUNE │──▶│ TRAIN │──▶│ EVALUATE │
│ Dataset │   │Features│   │80/20  │   │  K   │   │ Model │   │ Metrics  │
└─────────┘   └────────┘   └───────┘   └──────┘   └───────┘   └──────────┘
```

### Phase 1 — Load Dataset
Loads the built-in **Iris dataset** from scikit-learn: 150 samples, 4 features (sepal length/width, petal length/width), and 3 balanced classes (Setosa, Versicolor, Virginica — 50 samples each).

### Phase 2 — Feature Scaling
Applies **StandardScaler** to transform every feature to have mean = 0 and standard deviation = 1:
```python
scaler.fit_transform(X)
```
This matters because KNN is a **distance-based algorithm** — if one feature has a much larger numeric range than another, it would unfairly dominate the distance calculation. Scaling puts every feature on equal footing.

### Phase 3 — Train/Test Split (80/20)
Splits the data using `train_test_split()` with `stratify=y` to keep class proportions balanced in both sets:
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```
**Critical detail:** the scaler is fit only on the training data, then applied to the test data — this prevents **data leakage**, where information from the test set accidentally influences training.

### Phase 4 — Hyperparameter Tuning (Elbow Method)
KNN needs a value for **K** (how many neighbors to vote on). Instead of guessing, the script tests every K from 1 to 20 using **5-fold cross-validation** and picks the one with the highest accuracy. Results are shown as a horizontal bar chart directly in the terminal.

### Phase 5 — Train the Model
Trains the final `KNeighborsClassifier` using the optimal K found in Phase 4, then generates predictions on the unseen test set.

### Phase 6 — Evaluate
Prints a full evaluation report:
- **Confusion Matrix** — shows exactly which classes got mixed up
- **Classification Report** — Precision, Recall, F1-Score, and Support per class
- **Live Prediction Demo** — classifies one new sample and shows confidence scores for each possible class

---

## Features

| Feature | Description |
|---|---|
| **Full ML pipeline** | Load → Scale → Split → Tune → Train → Evaluate |
| **Automatic K tuning** | Elbow method with 5-fold cross-validation |
| **No data leakage** | Scaler fit only on training data |
| **Stratified split** | Preserves class balance in train/test sets |
| **Color terminal output** | Confusion matrix and metrics rendered with ANSI colors |
| **Live prediction demo** | Classifies a new sample with confidence breakdown |
| **No image files** | Everything displays directly in the terminal |

---

## Requirements

- Python 3.7 or higher
- **numpy**
- **scikit-learn**

No matplotlib, no seaborn, no chart files — this version is terminal-only by design, so it's lightweight and has fewer installation issues.

---

## How to Install

### Windows
```
python -m pip install numpy scikit-learn
```

### macOS / Linux
```bash
python3 -m pip install numpy scikit-learn
```

If `pip` isn't recognized, use `python -m pip install ...` instead.

---

## How to Run

### Windows
```
python data_classification_knn.py
```

### macOS / Linux
```bash
python3 data_classification_knn.py
```

---

## Example Output (abridged)

```
╔══════════════════════════════════════════════════════════╗
║   PROJECT 2 — Data Classification Using AI              ║
║   Iris Dataset · KNN · Supervised Learning              ║
║   DecodeLabs | Batch 2026                                ║
╚══════════════════════════════════════════════════════════╝

──────────────────────────────────────────────────────────
  // PHASE 4: PROCESS — Hyperparameter Tuning (Elbow Method)
──────────────────────────────────────────────────────────
   1     94.17%   ██████████████████████████
   3     95.83%   ████████████████████████████
   5     96.67%   █████████████████████████████   ◄ OPTIMAL
   ...

  ✔ Optimal K = 5  (CV Accuracy: 96.67%)

──────────────────────────────────────────────────────────
  // PHASE 6: OUTPUT — Model Evaluation
──────────────────────────────────────────────────────────
  ┌─────────────────────────────────────┐
  │         PERFORMANCE SUMMARY          │
  ├─────────────────────────────────────┤
  │  Accuracy  :   93.33%                │
  │  Macro F1  :   93.27%                │
  │  Optimal K :  5                       │
  │  Test Size :  30 samples              │
  └─────────────────────────────────────┘

  CONFUSION MATRIX
  Predicted →
                SETOS    VERSI    VIRGI
  SETOSA          10        0        0
  VERSICOLOR       0       10        0
  VIRGINICA        0        2        8

  CLASSIFICATION REPORT
  Class          Precision    Recall    F1-Score   Support
  ──────────────────────────────────────────────────────
  Setosa            100.0%    100.0%      100.0%        10
  Versicolor         83.3%    100.0%       90.9%        10
  Virginica         100.0%     80.0%       88.9%        10

  LIVE PREDICTION — New Sample
  Input  : Sepal=5.1cm × 3.5cm  |  Petal=1.4cm × 0.2cm
  Output : SETOSA
  Confidence:
    Setosa         100.0%  ██████████████████████████████
    Versicolor       0.0%
    Virginica        0.0%
```

---

## Understanding the Results

**Accuracy ≈ 93%** means the model correctly classified 93 out of every 100 flowers in the unseen test set.

**Setosa is always perfect (100% F1)** — this species is linearly separable from the other two based on petal measurements alone, so KNN never confuses it.

**Versicolor and Virginica occasionally overlap** — these two species have more similar petal/sepal proportions, so a few borderline cases get misclassified between them. This is expected and matches the known structure of the Iris dataset.

---

## How KNN Actually Works

KNN classifies a new point by:
1. Calculating the **Euclidean distance** from the new point to every point in the training set
2. Finding the **K closest neighbors**
3. Taking a **majority vote** of their class labels
4. Assigning that majority class to the new point

```
New flower measurement
        │
        ▼
  Find K=5 nearest training flowers (by distance)
        │
        ▼
  3 are Setosa, 1 is Versicolor, 1 is Virginica
        │
        ▼
  Majority vote → Predict: Setosa
```

There's no "training" in the traditional sense — KNN just memorizes the training data and compares new points against it at prediction time. This makes it simple to understand but slower on very large datasets.

---

## Project Requirements Checklist (Project 2 Spec)

| Requirement | Status |
|---|---|
| Load and prepare a dataset | ✅ Iris dataset (150 samples) |
| Feature scaling | ✅ StandardScaler |
| Train/test split | ✅ 80/20 stratified split |
| Train a classifier | ✅ KNeighborsClassifier |
| Confusion matrix | ✅ Full 3×3 matrix displayed |
| F1 Score | ✅ Per-class + macro average |
| No data leakage | ✅ Scaler fit on train only |

---

## File Structure

```
data_classification_knn.py    ← Single self-contained Python script
README.md                     ← This file
```

No dataset file is needed — the Iris dataset ships built into scikit-learn (`sklearn.datasets.load_iris()`).

---

## Why StandardScaler Matters for KNN

| Without Scaling | With Scaling |
|---|---|
| Petal Length (0.1–6.9 cm) dominates the distance calculation | All features contribute equally to distance |
| Sepal Width (2.0–4.4 cm) barely affects the result | Every feature is on the same scale (mean=0, std=1) |
| Misleading "nearest neighbors" | Genuinely nearest neighbors |

KNN has no internal way to know that "6.9 cm" and "4.4 cm" should be weighted differently just because their natural ranges differ — scaling fixes that.

---

## Notes

- This is genuine supervised machine learning — the model **learns** species boundaries from labeled training data, unlike Project 1's hardcoded chatbot rules.
- `random_state=42` is used throughout so results are **reproducible** — running the script multiple times gives the same split and the same accuracy.
- The optimal K is recalculated automatically every run via cross-validation rather than being hardcoded.

---

**DecodeLabs | AI Industrial Training Kit | Batch 2026**

