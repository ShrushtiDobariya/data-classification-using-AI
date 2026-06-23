# ============================================================
#  PROJECT 2 — Data Classification Using AI
#  DecodeLabs | Artificial Intelligence | Batch 2026
#
#  Pipeline  : Iris Dataset → StandardScaler → Train/Test Split
#              → KNN Classifier → Confusion Matrix + F1 Score
#  Libraries : scikit-learn, numpy (ONLY)
#  Install   : python -m pip install numpy scikit-learn
#  Run       : python data_classification_knn.py
# ============================================================

import numpy as np
from sklearn.datasets        import load_iris
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.metrics         import (confusion_matrix, accuracy_score,
                                     f1_score, precision_score, recall_score)

# ── ANSI Colors ─────────────────────────────────────────────
C = {
    "reset"  : "\033[0m",
    "bold"   : "\033[1m",
    "cyan"   : "\033[96m",
    "green"  : "\033[92m",
    "yellow" : "\033[93m",
    "orange" : "\033[38;5;208m",
    "navy"   : "\033[34m",
    "red"    : "\033[91m",
    "gray"   : "\033[90m",
    "white"  : "\033[97m",
}

def cl(text, *colors):
    codes = "".join(C[c] for c in colors)
    return f"{codes}{text}{C['reset']}"

def section(title):
    print()
    print(cl("─" * 60, "navy"))
    print(cl(f"  // {title}", "cyan", "bold"))
    print(cl("─" * 60, "navy"))


# ════════════════════════════════════════════════════════════
#  HEADER
# ════════════════════════════════════════════════════════════
print()
print(cl("╔══════════════════════════════════════════════════════════╗", "navy", "bold"))
print(cl("║   PROJECT 2 — Data Classification Using AI              ║", "navy", "bold"))
print(cl("║   Iris Dataset · KNN · Supervised Learning              ║", "gray"))
print(cl("║   DecodeLabs | Batch 2026                               ║", "gray"))
print(cl("╚══════════════════════════════════════════════════════════╝", "navy", "bold"))


# ════════════════════════════════════════════════════════════
#  PHASE 1 — LOAD DATASET
# ════════════════════════════════════════════════════════════
section("PHASE 1: INPUT — Load Iris Dataset")

iris        = load_iris()
X           = iris.data
y           = iris.target
CLASS_NAMES = iris.target_names
FEAT_NAMES  = iris.feature_names

print(cl("  Total Samples  : ", "gray") + cl("150", "white", "bold"))
print(cl("  Features       : ", "gray") + cl("4", "white", "bold")
      + cl("  (Sepal Length, Sepal Width, Petal Length, Petal Width)", "gray"))
print(cl("  Classes        : ", "gray") + cl("3", "white", "bold")
      + cl("  (Setosa · Versicolor · Virginica)", "gray"))
print(cl("  Class Balance  : ", "gray")
      + "  ".join([cl(f"{n.capitalize()}: {int(np.sum(y==i))}", "green")
                   for i, n in enumerate(CLASS_NAMES)]))

print()
print(cl("  Sample rows (first 5):", "yellow", "bold"))
print(cl(f"  {'#':<5}" + "".join(f"{n[:12]:<14}" for n in FEAT_NAMES) + "Label", "gray"))
print(cl("  " + "─" * 70, "gray"))
for i in range(5):
    row = (f"  {i+1:<5}"
           + "".join(f"{X[i,j]:<14.1f}" for j in range(4))
           + CLASS_NAMES[y[i]].capitalize())
    print(cl(row, "white"))
print(cl("  ... 145 more rows", "gray"))


# ════════════════════════════════════════════════════════════
#  PHASE 2 — FEATURE SCALING
# ════════════════════════════════════════════════════════════
section("PHASE 2: PROCESS — Feature Scaling (StandardScaler)")

print(cl("  Before Scaling:", "yellow", "bold"))
print(cl(f"  {'Feature':<28} {'Mean':>8}  {'Std':>8}", "gray"))
print(cl("  " + "─" * 48, "gray"))
for i, name in enumerate(FEAT_NAMES):
    print(f"  {cl(name[:26], 'white'):<35}"
          f"  {cl(f'{X[:,i].mean():.3f}', 'orange'):>15}"
          f"  {cl(f'{X[:,i].std():.3f}', 'orange'):>15}")

print()
print(cl("  After Scaling (mean=0, std=1):", "yellow", "bold"))
print(cl(f"  {'Feature':<28} {'Mean':>8}  {'Std':>8}", "gray"))
print(cl("  " + "─" * 48, "gray"))
scaler_display = StandardScaler()
X_disp = scaler_display.fit_transform(X)
for i, name in enumerate(FEAT_NAMES):
    print(f"  {cl(name[:26], 'white'):<35}"
          f"  {cl(f'{X_disp[:,i].mean():.3f}', 'green'):>15}"
          f"  {cl(f'{X_disp[:,i].std():.3f}', 'green'):>15}")

print()
print(cl("  ✔ Larger features no longer dominate KNN distance.", "cyan"))


# ════════════════════════════════════════════════════════════
#  PHASE 3 — TRAIN / TEST SPLIT (80/20)
# ════════════════════════════════════════════════════════════
section("PHASE 3: PROCESS — Train / Test Split (80 / 20)")

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Fit scaler ONLY on train — no data leakage
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

train_size = len(y_train)
test_size  = len(y_test)

print(cl(f"  Total   : 150 samples", "white"))
print(cl(f"  Train   : {train_size} samples  (80%)", "green", "bold"))
print(cl(f"  Test    : {test_size} samples  (20%)", "orange", "bold"))
print()
print(cl("  Class distribution:", "yellow", "bold"))
print(cl(f"  {'Class':<16} {'Train':>8}  {'Test':>8}", "gray"))
print(cl("  " + "─" * 35, "gray"))
for i, name in enumerate(CLASS_NAMES):
    tr = int(np.sum(y_train == i))
    te = int(np.sum(y_test == i))
    print(f"  {cl(name.capitalize(), 'white'):<23}"
          f"  {cl(str(tr), 'green'):>15}"
          f"  {cl(str(te), 'orange'):>15}")

print()
print(cl("  ✔ Scaler fit on train data only — no data leakage.", "cyan"))
print(cl("  ✔ stratify=y keeps class balance in both sets.", "cyan"))


# ════════════════════════════════════════════════════════════
#  PHASE 4 — FIND OPTIMAL K (Elbow Method)
# ════════════════════════════════════════════════════════════
section("PHASE 4: PROCESS — Hyperparameter Tuning (Elbow Method)")

k_range   = range(1, 21)
cv_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    cv  = cross_val_score(knn, X_train, y_train, cv=5, scoring="accuracy")
    cv_scores.append(cv.mean())

best_k   = list(k_range)[int(np.argmax(cv_scores))]
best_acc = max(cv_scores)

print(cl("  K    CV Accuracy   Bar", "gray", "bold"))
print(cl("  " + "─" * 50, "gray"))
for k, score in zip(k_range, cv_scores):
    bar    = "█" * int(score * 30)
    marker = cl(" ◄ OPTIMAL", "green", "bold") if k == best_k else ""
    kstr   = cl(f"  {k:>2}", "orange" if k == best_k else "white")
    sstr   = cl(f"   {score*100:>6.2f}%   ", "green" if k == best_k else "gray")
    bstr   = cl(bar, "green" if k == best_k else "navy")
    print(f"{kstr}{sstr}{bstr}{marker}")

print()
print(cl(f"  ✔ Optimal K = {best_k}  (CV Accuracy: {best_acc*100:.2f}%)", "green", "bold"))


# ════════════════════════════════════════════════════════════
#  PHASE 5 — TRAIN FINAL MODEL
# ════════════════════════════════════════════════════════════
section(f"PHASE 5: PROCESS — Train KNN Classifier (K={best_k})")

knn_final = KNeighborsClassifier(n_neighbors=best_k)
knn_final.fit(X_train, y_train)
y_pred = knn_final.predict(X_test)

print(cl(f"  Model     : KNeighborsClassifier(n_neighbors={best_k})", "white"))
print(cl(f"  Algorithm : Euclidean distance + majority vote", "white"))
print(cl(f"  Train set : {train_size} samples", "white"))
print(cl(f"  Test set  : {test_size} samples", "white"))
print()
print(cl("  ✔ Model trained successfully.", "cyan"))


# ════════════════════════════════════════════════════════════
#  PHASE 6 — EVALUATION
# ════════════════════════════════════════════════════════════
section("PHASE 6: OUTPUT — Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
cm       = confusion_matrix(y_test, y_pred)
prec_arr = precision_score(y_test, y_pred, average=None)
rec_arr  = recall_score(y_test, y_pred, average=None)
f1_arr   = f1_score(y_test, y_pred, average=None)

# ── Summary Box ──────────────────────────────────────────
print(cl("  ┌─────────────────────────────────────┐", "navy"))
print(cl("  │         PERFORMANCE SUMMARY          │", "navy"))
print(cl("  ├─────────────────────────────────────┤", "navy"))
print(cl("  │", "navy")
      + cl(f"  Accuracy  :  {accuracy*100:>6.2f}%                ", "green", "bold")
      + cl("│", "navy"))
print(cl("  │", "navy")
      + cl(f"  Macro F1  :  {macro_f1*100:>6.2f}%                ", "orange", "bold")
      + cl("│", "navy"))
print(cl("  │", "navy")
      + cl(f"  Optimal K :  {best_k:<6}                   ", "cyan")
      + cl("│", "navy"))
print(cl("  │", "navy")
      + cl(f"  Test Size :  {test_size} samples                ", "white")
      + cl("│", "navy"))
print(cl("  └─────────────────────────────────────┘", "navy"))

# ── Confusion Matrix ─────────────────────────────────────
print()
print(cl("  CONFUSION MATRIX", "yellow", "bold"))
print(cl("  (Rows = Actual,  Columns = Predicted)", "gray"))
print()
print("  " + " " * 14
      + "  ".join([cl(f"{n[:5].upper():^7}", "white", "bold") for n in CLASS_NAMES]))
print(cl("  " + "─" * 42, "gray"))
for i, row in enumerate(cm):
    row_label = cl(f"  {CLASS_NAMES[i][:7].upper():<12}", "white", "bold")
    cells = ""
    for j, val in enumerate(row):
        if i == j:
            cells += cl(f"  {val:^7}", "green", "bold")
        elif val > 0:
            cells += cl(f"  {val:^7}", "red")
        else:
            cells += cl(f"  {'0':^7}", "gray")
    print(f"{row_label}{cells}")
print(cl("  " + "─" * 42, "gray"))
print(cl("  Green = Correct (TP)     Red = Misclassified", "gray"))

# ── Classification Report ────────────────────────────────
print()
print(cl("  CLASSIFICATION REPORT", "yellow", "bold"))
print(cl("  " + "─" * 58, "gray"))
print(cl(f"  {'Class':<14} {'Precision':>10}  {'Recall':>8}"
         f"  {'F1-Score':>10}  {'Support':>8}", "gray"))
print(cl("  " + "─" * 58, "gray"))
for i, name in enumerate(CLASS_NAMES):
    p   = prec_arr[i]
    r   = rec_arr[i]
    f   = f1_arr[i]
    sup = int(np.sum(y_test == i))
    fc  = "green" if f >= 0.95 else ("yellow" if f >= 0.80 else "red")
    print(f"  {cl(name.capitalize(), 'white'):<23}"
          f"  {cl(f'{p*100:.1f}%', 'cyan'):>18}"
          f"  {cl(f'{r*100:.1f}%', 'cyan'):>18}"
          f"  {cl(f'{f*100:.1f}%', fc, 'bold'):>18}"
          f"  {cl(str(sup), 'gray'):>15}")
print(cl("  " + "─" * 58, "gray"))
print(f"  {cl('Macro Avg', 'white'):<23}"
      f"  {cl(f'{prec_arr.mean()*100:.1f}%', 'cyan'):>18}"
      f"  {cl(f'{rec_arr.mean()*100:.1f}%', 'cyan'):>18}"
      f"  {cl(f'{macro_f1*100:.1f}%', 'green', 'bold'):>18}"
      f"  {cl(str(test_size), 'gray'):>15}")

# ── Live Prediction ──────────────────────────────────────
print()
print(cl("  LIVE PREDICTION — New Sample", "yellow", "bold"))
sample    = np.array([[5.1, 3.5, 1.4, 0.2]])
sample_sc = scaler.transform(sample)
pred      = knn_final.predict(sample_sc)[0]
proba     = knn_final.predict_proba(sample_sc)[0]

print(cl(f"  Input  : Sepal={sample[0,0]}cm x {sample[0,1]}cm"
         f"  |  Petal={sample[0,2]}cm x {sample[0,3]}cm", "white"))
print(cl(f"  Output : {CLASS_NAMES[pred].upper()}", "green", "bold"))
print(cl("  Confidence:", "gray"))
for i, name in enumerate(CLASS_NAMES):
    bar = "█" * int(proba[i] * 30)
    print(f"    {cl(name.capitalize(), 'white'):<14}"
          f" {cl(f'{proba[i]*100:>5.1f}%', 'cyan')}"
          f"  {cl(bar, 'green' if i == pred else 'gray')}")


# ════════════════════════════════════════════════════════════
#  PIPELINE SUMMARY
# ════════════════════════════════════════════════════════════
section("PIPELINE COMPLETE")

steps = [
    ("1", "INPUT",    "Iris dataset — 150 samples, 4 features, 3 classes"),
    ("2", "SCALE",    "StandardScaler → mean=0, std=1 (fit on train only)"),
    ("3", "SPLIT",    f"train_test_split — {train_size} train / {test_size} test (stratified)"),
    ("4", "TUNE",     f"Elbow method — CV across K=1..20 → Optimal K={best_k}"),
    ("5", "TRAIN",    f"KNeighborsClassifier(n_neighbors={best_k}).fit(X_train)"),
    ("6", "EVALUATE", f"Accuracy={accuracy*100:.1f}%  |  Macro F1={macro_f1*100:.1f}%"),
]

print(cl(f"  {'#':<4} {'Stage':<12} Detail", "gray"))
print(cl("  " + "─" * 56, "gray"))
for num, stage, detail in steps:
    print(f"  {cl(num, 'orange', 'bold'):<4}"
          f"  {cl(stage, 'cyan'):<20}"
          f"  {cl(detail, 'white')}")

print()
print(cl("  ✔ Project 2 complete!", "green", "bold"))
print(cl("  " + "─" * 56, "gray"))
print()
