"""
train_ann.py
============
ANN-Based Student Performance Evaluator — Training Pipeline
Tasks 1, 3, 4, 5, 6, 8
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

# ─────────────────────────────────────────────
# TASK 1 — Understand the Dataset
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 1 — Dataset Overview")
print("=" * 60)

df = pd.read_excel("dataset.xlsx")

print(f"\nShape : {df.shape}  →  {df.shape[0]} students, {df.shape[1]} columns")
print(f"\nColumn names : {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head().to_string())
print("\nData types:")
print(df.dtypes.to_string())
print("\nTarget distribution (result):")
print(df["result"].value_counts().to_string())

print("""
Column meanings
───────────────
attendance  : % of classes attended (30–100)
assignment  : assignment marks (10–100)
quiz        : quiz marks (14–100)
mid         : midterm exam marks (0–100)
study_hours : weekly self-study hours (1–15)
result      : 0 = Fail/Low,  1 = Pass/High  ← target

Problem type : CLASSIFICATION (binary)
Justification: 'result' has only two discrete classes (0 / 1).
               We are predicting a category, not a continuous value.
""")

# ─────────────────────────────────────────────
# TASK 3 — Data Preprocessing
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 3 — Preprocessing")
print("=" * 60)

FEATURE_COLS = ["attendance", "assignment", "quiz", "mid", "study_hours"]
TARGET_COL   = "result"

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
X_test_scaled  = scaler.transform(X_test)        # transform test with same params

print(f"Training samples : {X_train.shape[0]}")
print(f"Testing  samples : {X_test.shape[0]}")
print(f"Feature columns  : {FEATURE_COLS}")
print("""
Why scaling?
  ANN weights are adjusted via gradient descent. If features have very
  different ranges (e.g. attendance 30–100 vs study_hours 1–15), the
  network converges slowly or gets stuck. StandardScaler brings every
  feature to zero-mean, unit-variance so all inputs contribute equally
  to learning.
""")

# ─────────────────────────────────────────────
# TASK 4 — Build ANN Model
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 4 — ANN Architecture")
print("=" * 60)

# Architecture: 5 inputs → hidden(64) → hidden(32) → output(2 classes)
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),   # two hidden layers
    activation="relu",             # ReLU: fast, avoids vanishing gradient
    solver="adam",                 # adaptive learning-rate optimiser
    max_iter=500,
    random_state=42,
    verbose=False,
    early_stopping=True,           # stop if val loss stops improving
    validation_fraction=0.1,
    n_iter_no_change=20,
)

print(f"""
Architecture
  Input  layer : {len(FEATURE_COLS)} neurons  (one per feature)
  Hidden layer 1: 64 neurons  + ReLU activation
  Hidden layer 2: 32 neurons  + ReLU activation
  Output layer  : 2 neurons   (class 0 / class 1)  + Softmax

Key concepts
  Neuron          : a unit that computes a weighted sum of its inputs
                    and passes it through an activation function.
  Activation fn   : ReLU  →  max(0, x)  — introduces non-linearity so
                    the network can learn complex decision boundaries.
  Hidden layer    : intermediate layers that extract abstract features.
  Solver (Adam)   : adapts the learning rate per-parameter using
                    running estimates of first & second gradient moments.
""")

# ─────────────────────────────────────────────
# TASK 5 — Train the Model
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 5 — Training")
print("=" * 60)

model.fit(X_train_scaled, y_train)

print(f"Training complete.")
print(f"  Iterations run   : {model.n_iter_}")
print(f"  Converged        : {model.n_iter_ < model.max_iter}")
print(f"  Final loss       : {model.loss_:.6f}")
best = model.best_loss_ if model.best_loss_ is not None else model.loss_
print(f"  Best val loss    : {best:.6f}")

# ─────────────────────────────────────────────
# TASK 6 — Evaluate the Model
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 6 — Evaluation")
print("=" * 60)

y_pred = model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
cm  = confusion_matrix(y_test, y_pred)
cr  = classification_report(y_test, y_pred, target_names=["Fail (0)", "Pass (1)"])

print(f"Accuracy : {acc * 100:.2f}%\n")
print("Confusion Matrix:")
print(cm)
print(f"\n  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}\n")
print("Classification Report:")
print(cr)

print(f"""
Interpretation
  Accuracy {acc*100:.1f}% means the model correctly predicts student
  outcome for {acc*100:.1f} out of every 100 new students.
  FP ({cm[0,1]}) = students predicted to pass who actually failed.
  FN ({cm[1,0]}) = students predicted to fail who actually passed.
  In an educational setting, reducing FN is usually more important
  (we do not want to miss struggling students).
""")

# Confusion matrix plot
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"]).plot(ax=ax, cmap="Blues")
ax.set_title("Confusion Matrix — Test Set")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.close()
print("Saved → confusion_matrix.png")

# Loss curve plot
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(model.loss_curve_, label="Training loss", color="#2563EB")
if hasattr(model, "validation_scores_"):
    ax.plot(model.validation_scores_, label="Validation score", color="#16A34A", linestyle="--")
ax.set_xlabel("Iteration")
ax.set_ylabel("Loss / Score")
ax.set_title("Training Loss Curve")
ax.legend()
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=120)
plt.close()
print("Saved → loss_curve.png")

# ─────────────────────────────────────────────
# TASK 8 — Save Model & Scaler
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 8 — Saving Artefacts")
print("=" * 60)

joblib.dump(model,  "model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("""
Saved:
  model.joblib   — the trained ANN weights and architecture
  scaler.joblib  — the fitted StandardScaler (mean & std of training data)

Why save both?
  The scaler must use the SAME mean/std used during training.
  If we re-fit a new scaler on test/live data, the numbers will be
  different and the model will receive inputs in the wrong range,
  producing garbage predictions.
""")

print("=" * 60)
print("Training pipeline complete ✓")
print("=" * 60)
