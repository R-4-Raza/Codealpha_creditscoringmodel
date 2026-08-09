# Credit Scoring Model - Training Script

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


# ==========================================
# 1. Load Dataset
# ==========================================

train_df = pd.read_csv("cs-training.csv")
test_df = pd.read_csv("cs-test.csv")

print("Training Shape:", train_df.shape)
print("Test Shape:", test_df.shape)


# ==========================================
# 2. Remove Unnecessary Index Column
# ==========================================

if "Unnamed: 0" in train_df.columns:
    train_df.drop("Unnamed: 0", axis=1, inplace=True)

if "Unnamed: 0" in test_df.columns:
    test_df.drop("Unnamed: 0", axis=1, inplace=True)


# ==========================================
# 3. Handle Missing Values
# ==========================================

train_df.fillna(
    train_df.median(numeric_only=True),
    inplace=True
)

test_df.fillna(
    test_df.median(numeric_only=True),
    inplace=True
)


# ==========================================
# 4. Separate Features and Target
# ==========================================

X = train_df.drop("SeriousDlqin2yrs", axis=1)
y = train_df["SeriousDlqin2yrs"]


# ==========================================
# 5. Split Training and Validation Data
# ==========================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. Create Random Forest Model
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 7. Train Model
# ==========================================

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 8. Make Predictions
# ==========================================

y_pred = model.predict(X_valid)

y_prob = model.predict_proba(X_valid)[:, 1]


# ==========================================
# 9. Calculate Evaluation Metrics
# ==========================================

accuracy = accuracy_score(y_valid, y_pred)
precision = precision_score(y_valid, y_pred)
recall = recall_score(y_valid, y_pred)
f1 = f1_score(y_valid, y_pred)
roc_auc = roc_auc_score(y_valid, y_prob)


print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy  :", round(accuracy, 4))
print("Precision :", round(precision, 4))
print("Recall    :", round(recall, 4))
print("F1 Score  :", round(f1, 4))
print("ROC-AUC   :", round(roc_auc, 4))


# ==========================================
# 10. Classification Report
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_valid,
        y_pred
    )
)


# ==========================================
# 11. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_valid,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Default", "Default"]
)

disp.plot()

plt.title("Confusion Matrix")
plt.show()


# ==========================================
# 12. ROC Curve
# ==========================================

RocCurveDisplay.from_predictions(
    y_valid,
    y_prob
)

plt.title("ROC Curve")
plt.show()


# ==========================================
# 13. Feature Importance
# ==========================================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance = importance.sort_values()

plt.figure(figsize=(8, 6))

importance.plot(
    kind="barh"
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Feature Importance")

plt.tight_layout()
plt.show()


# ==========================================
# 14. Save Trained Model
# ==========================================

joblib.dump(
    model,
    "credit_scoring_model.pkl"
)

print("\nModel Saved Successfully!")
