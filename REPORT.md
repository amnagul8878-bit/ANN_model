# Task 11 — Final Explanation Report
## ANN-Based Student Performance Evaluator

---

### 1. What is an ANN in your own words?

An **Artificial Neural Network (ANN)** is a computational model loosely
inspired by the human brain. It is made up of layers of small units called
**neurons**. Each neuron receives some numbers as input, multiplies them by
learned weights, adds a bias, passes the sum through an *activation function*,
and forwards the result to the next layer.

During training the network sees thousands of examples, compares its guesses
to the correct answers, and slowly adjusts every weight so its guesses improve.
This process — called **backpropagation with gradient descent** — repeats until
the predictions are good enough.

---

### 2. What function did your model learn?

The model learned an approximation of:

```
f(attendance, assignment, quiz, mid, study_hours) → {0 = Fail, 1 = Pass}
```

Internally this is a composition of linear transformations and ReLU
activations across two hidden layers (64 → 32 neurons), ending in a
Softmax output that produces a probability for each class. The model
discovered which combinations of features (e.g., high attendance *and*
high study hours) are strong predictors of passing.

---

### 3. How does the system evaluate a new student?

1. The user provides the five feature values.
2. `evaluate_student()` in `predict.py` packages them into a NumPy array.
3. The **same StandardScaler** fitted on training data transforms the values
   (ensuring inputs are on the expected scale).
4. The scaled array is fed forward through the ANN — matrix multiplications,
   ReLU activations, Softmax — yielding two probabilities (Fail / Pass).
5. The class with the higher probability is the prediction.
6. A confidence score and human-readable interpretation are returned.

---

### 4. Why is scaling important?

`StandardScaler` subtracts the training-set mean and divides by the
training-set standard deviation for each feature:

```
x_scaled = (x - mean_train) / std_train
```

Without scaling:
- Features with large numeric ranges (e.g., `assignment` 10–100) dominate
  features with small ranges (e.g., `study_hours` 1–15).
- The gradient descent solver takes unequal steps in different directions,
  causing slow or unstable convergence.
- The trained weights become unreliable for features with small ranges.

With scaling every feature contributes equally, and the network converges
faster and more reliably.

---

### 5. Limitations of the model

| Limitation | Detail |
|---|---|
| **Synthetic data** | Trained on artificially generated data; real exam marks may have different distributions. |
| **Binary output** | Predicts only Pass / Fail — no nuance (e.g., borderline cases get forced into one bucket). |
| **No explainability** | An MLP is a black-box; it cannot say *which* feature caused the prediction. |
| **Fixed feature set** | Cannot use new information (e.g., socioeconomic factors) without retraining. |
| **Class imbalance risk** | If real data has very few failures, the model may be biased toward predicting Pass. |
| **No temporal modelling** | Treats all features as a snapshot; does not capture trends over time. |

---

### Bonus — Comparison: ANN vs Logistic Regression

| Aspect | ANN (MLP) | Logistic Regression |
|---|---|---|
| Decision boundary | Non-linear (flexible) | Linear (straight hyperplane) |
| Interpretability | Low | High (readable coefficients) |
| Data needed | More | Less |
| Training time | Longer | Near-instant |
| Performance here | ✅ Higher | ✅ Good baseline |

For this dataset both models perform similarly; ANN has a slight edge
because it can capture non-linear interactions (e.g., low attendance *and*
low study hours together being especially harmful).
