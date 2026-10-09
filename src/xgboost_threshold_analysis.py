import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)


# ============================================
# 1. LOAD DATA
# ============================================

df = pd.read_csv("../data/data.csv")

target_mapping = {
    "Dropout": 1,
    "Graduate": 0,
    "Enrolled": 0
}

df["Target"] = df["Target"].map(target_mapping)

X = df.drop(columns=["Target"])
y = df["Target"]


# ============================================
# 2. SAME TRAIN / TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================
# 3. MODEL B FEATURES
# ============================================

model_b_features = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance\t",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",

    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",

    "Unemployment rate",
    "Inflation rate",
    "GDP"
]


X_train = X_train[model_b_features]
X_test = X_test[model_b_features]


# ============================================
# 4. LOAD PREPROCESSOR + MODEL
# ============================================

preprocessor = joblib.load(
    "../models/model_b_preprocessor.pkl"
)

model = joblib.load(
    "../models/xgboost_model_b.pkl"
)


# ============================================
# 5. PREPROCESS
# ============================================

X_test_processed = preprocessor.transform(X_test)


# ============================================
# 6. GET PROBABILITIES
# ============================================

y_probability = model.predict_proba(
    X_test_processed
)[:, 1]


# ============================================
# 7. THRESHOLD ANALYSIS
# ============================================

thresholds = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70
]

print("\n============================================")
print("XGBOOST THRESHOLD ANALYSIS - MODEL B")
print("============================================")

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
    f"{'FN':<8}"
    f"{'TP':<8}"
)

results = []

for threshold in thresholds:

    y_pred_threshold = (
        y_probability >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        y_pred_threshold
    )

    precision = precision_score(
        y_test,
        y_pred_threshold,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred_threshold,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred_threshold,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred_threshold
    )

    tn, fp, fn, tp = cm.ravel()

    print(
        f"{threshold:<12.2f}"
        f"{accuracy:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
        f"{fn:<8}"
        f"{tp:<8}"
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_negatives": fn,
        "true_positives": tp
    })


# ============================================
# 8. SAVE RESULTS
# ============================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "../results/xgboost_threshold_analysis.csv",
    index=False
)

print("\nThreshold analysis saved successfully!")

print(
    "\nSaved file:"
    " ../results/xgboost_threshold_analysis.csv"
)