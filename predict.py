"""
predict.py
==========
Task 7 — Core evaluation function for new students.

This file can be imported by app.py or called directly from the
command line for quick one-off predictions.
"""

import joblib
import numpy as np

# Load saved artefacts once at import time
_model  = joblib.load("model.joblib")
_scaler = joblib.load("scaler.joblib")

# ─────────────────────────────────────────────────────────────────
# Task 7 — Core function  (the learned mapping  x → y)
# ─────────────────────────────────────────────────────────────────
def evaluate_student(
    attendance: float,
    assignment: float,
    quiz: float,
    mid: float,
    study_hours: float,
) -> dict:
    """
    Predict whether a student passes or fails.

    Parameters
    ----------
    attendance   : % attendance (0–100)
    assignment   : assignment marks (0–100)
    quiz         : quiz marks (0–100)
    mid          : midterm marks (0–100)
    study_hours  : weekly study hours (1–15)

    Returns
    -------
    dict with keys:
        predicted_class  : 0 (Fail) or 1 (Pass)
        label            : "Pass" / "Fail"
        confidence       : probability of the predicted class (0–1)
        probabilities    : {"Fail": p0, "Pass": p1}
        interpretation   : human-readable advice string
    """
    # 1. Build feature vector
    features = np.array([[attendance, assignment, quiz, mid, study_hours]])

    # 2. Apply the SAME scaling used during training
    features_scaled = _scaler.transform(features)

    # 3. ANN forward pass → class prediction + probabilities
    predicted_class = int(_model.predict(features_scaled)[0])
    probabilities   = _model.predict_proba(features_scaled)[0]  # [p_fail, p_pass]

    label      = "Pass" if predicted_class == 1 else "Fail"
    confidence = float(probabilities[predicted_class])

    # 4. Build a simple interpretation
    if predicted_class == 1:
        if confidence >= 0.80:
            interpretation = "Strong Pass — student is performing very well."
        else:
            interpretation = "Marginal Pass — student is on track but should maintain effort."
    else:
        if confidence >= 0.80:
            interpretation = "High-risk Fail — immediate intervention is recommended."
        else:
            interpretation = "Marginal Fail — student is close to the boundary; additional support may help."

    return {
        "predicted_class": predicted_class,
        "label":           label,
        "confidence":      round(confidence, 4),
        "probabilities":   {
            "Fail": round(float(probabilities[0]), 4),
            "Pass": round(float(probabilities[1]), 4),
        },
        "interpretation":  interpretation,
    }


# ─────────────────────────────────────────────────────────────────
# Task 9 Option A — Command-line interface
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  Student Performance Evaluator (CLI)")
    print("=" * 50)

    try:
        attendance  = float(input("Attendance  (0–100): "))
        assignment  = float(input("Assignment  (0–100): "))
        quiz        = float(input("Quiz        (0–100): "))
        mid         = float(input("Midterm     (0–100): "))
        study_hours = float(input("Study hours (1–15) : "))
    except ValueError:
        print("Invalid input — please enter numeric values.")
        raise SystemExit(1)

    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    print("\n" + "─" * 50)
    print(f"  Prediction   : {result['label']}")
    print(f"  Confidence   : {result['confidence'] * 100:.1f}%")
    print(f"  Fail prob    : {result['probabilities']['Fail'] * 100:.1f}%")
    print(f"  Pass prob    : {result['probabilities']['Pass'] * 100:.1f}%")
    print(f"  Interpretation: {result['interpretation']}")
    print("─" * 50)
