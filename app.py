"""
app.py
======
Task 9 Option B — Streamlit web interface for the Student Performance Evaluator.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from predict import evaluate_student

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ── Title ─────────────────────────────────────────────────────────
st.title("🎓 ANN Student Performance Evaluator")
st.markdown(
    "Enter a student's academic details below. "
    "The trained Artificial Neural Network will predict whether "
    "the student will **Pass** or **Fail**."
)
st.divider()

# ── Input sliders ─────────────────────────────────────────────────
st.subheader("📋 Student Input")

col1, col2 = st.columns(2)

with col1:
    attendance  = st.slider("Attendance (%)",        min_value=0,  max_value=100, value=70, step=1)
    assignment  = st.slider("Assignment Marks",       min_value=0,  max_value=100, value=65, step=1)
    quiz        = st.slider("Quiz Marks",             min_value=0,  max_value=100, value=60, step=1)

with col2:
    mid         = st.slider("Midterm Marks",          min_value=0,  max_value=100, value=55, step=1)
    study_hours = st.slider("Weekly Study Hours",     min_value=1,  max_value=15,  value=7,  step=1)

st.divider()

# ── Predict button ────────────────────────────────────────────────
if st.button("🔍 Evaluate Student", use_container_width=True, type="primary"):

    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    # ── Result card ───────────────────────────────────────────────
    st.subheader("📊 Prediction Result")

    label = result["label"]
    conf  = result["confidence"]
    p_fail = result["probabilities"]["Fail"]
    p_pass = result["probabilities"]["Pass"]

    if label == "Pass":
        st.success(f"✅  **{label}**  —  Confidence: {conf*100:.1f}%")
    else:
        st.error(f"❌  **{label}**  —  Confidence: {conf*100:.1f}%")

    st.info(f"💬 {result['interpretation']}")

    # ── Probability bar chart ─────────────────────────────────────
    st.subheader("📈 Class Probabilities")

    prob_df = pd.DataFrame({
        "Outcome":     ["Fail", "Pass"],
        "Probability": [p_fail, p_pass],
    })

    fig, ax = plt.subplots(figsize=(5, 2.5))
    colors = ["#EF4444", "#22C55E"]
    bars = ax.barh(prob_df["Outcome"], prob_df["Probability"], color=colors, height=0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.set_title("ANN Output Probabilities")
    for bar, val in zip(bars, prob_df["Probability"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val*100:.1f}%", va="center", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Feature summary table ─────────────────────────────────────
    st.subheader("📋 Feature Summary")
    summary = pd.DataFrame({
        "Feature":       ["Attendance", "Assignment", "Quiz", "Midterm", "Study Hours"],
        "Value":         [attendance, assignment, quiz, mid, study_hours],
        "Typical Range": ["30–100", "10–100", "14–100", "0–100", "1–15"],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ── Info expander ─────────────────────────────────────────────────
st.divider()
with st.expander("ℹ️ How does this work?"):
    st.markdown("""
**Artificial Neural Network (ANN)**  
An ANN learns patterns from historical student data. It finds a
mathematical function **f(x) → y** where:

- **x** = student features (attendance, marks, study hours)
- **y** = predicted result (Pass / Fail)

**Architecture used:**  
`5 inputs → 64 neurons (ReLU) → 32 neurons (ReLU) → 2 outputs (Softmax)`

**Why scaling?**  
Features like attendance (30–100) and study_hours (1–15) are on different
scales. StandardScaler normalises them so no single feature dominates.

**Limitations:**  
- Trained on synthetic data — real-world accuracy may differ  
- Binary output only (Pass/Fail); does not capture nuanced performance  
- Cannot explain *why* a student might fail (no built-in explainability)
    """)

st.caption("ANN model trained with scikit-learn MLPClassifier · Assignment project")
