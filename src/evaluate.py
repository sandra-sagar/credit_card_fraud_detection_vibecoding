import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from data_load import load_raw
from preprocess import prepare_features
from models.isolation_forest import load_model, predict_scores


print("Loading data...")
df = load_raw("data/raw/creditcard.csv")

print("Preparing features...")
X, y = prepare_features(df)

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Loading model...")
model = load_model("artifacts/iforest.joblib")

print("Computing anomaly scores...")
scores = predict_scores(model, X_test)

# Calculate threshold based on true fraud rate
fraud_rate = (y_test.sum() / len(y_test)) * 100
k = 100 - fraud_rate  # Top k% are labeled as fraud
threshold = np.percentile(scores, k)
predictions = (scores >= threshold).astype(int)

print("Computing metrics...")
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, predictions, average="binary"
)
roc_auc = roc_auc_score(y_test, scores)
pr_auc = average_precision_score(y_test, scores)
cm = confusion_matrix(y_test, predictions).tolist()

print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}  ROC-AUC: {roc_auc:.4f}  PR-AUC: {pr_auc:.4f}")

results = {
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "confusion_matrix": cm,
}

with open("artifacts/results_iforest.json", "w") as f:
    json.dump(results, f, indent=2)

print("Results saved to artifacts/results_iforest.json")

