# Logistic Regression - Breast Cancer Detection

A supervised machine learning project that predicts whether a tumor is **Malignant (cancerous)** or **Benign (not cancerous)** using Logistic Regression.

## Output

The model gives binary output:
- `0` → Cancer **Yes** (Malignant)
- `1` → Cancer **No** (Benign)

## Dataset

Uses the built-in **Breast Cancer Wisconsin Dataset** from `sklearn.datasets`.
- 569 samples, 30 features
- Features include measurements like radius, texture, perimeter, area, smoothness, etc.

## How It Works

1. **Load Data** – Load breast cancer dataset and split into features (X) and labels (y)
2. **Split Data** – 80% for training, 20% for testing (`random_state=42` for consistent splits)
3. **Scale Features** – Apply `StandardScaler` to bring all feature values to the same scale so the model isn't confused by varying magnitudes
4. **Train Model** – Fit `LogisticRegression` on training data
5. **Predict** – Predict labels on test data
6. **Evaluate** – Check accuracy, classification report, and confusion matrix

## Requirements

```
pandas
scikit-learn
matplotlib
```

Install with:
```bash
pip install pandas scikit-learn matplotlib
```

## Run

```bash
python task.py
```

## Output Metrics

- **Accuracy Score** – Overall correct predictions
- **Classification Report** – Precision, Recall, F1-score per class
- **Confusion Matrix** – Visual plot showing correct vs incorrect predictions
