import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split


# ============================================
# 1. LOAD DATA
# ============================================

df = pd.read_csv("../data/data.csv")

print("Dataset Shape:", df.shape)


# ============================================
# 2. TARGET MAPPING
# ============================================

target_mapping = {
    "Dropout": 1,
    "Graduate": 0,
    "Enrolled": 0
}

df["Target"] = df["Target"].map(target_mapping)

X = df.drop(columns=["Target"])
y = df["Target"]


# ============================================
# 3. TRAIN / TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================
# 4. MODEL B FEATURES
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
# 5. LOAD PREPROCESSOR
# ============================================

preprocessor = joblib.load(
    "../models/model_b_preprocessor.pkl"
)


# ============================================
# 6. PREPROCESS DATA
# ============================================

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Processed training data:", X_train_processed.shape)
print("Processed testing data:", X_test_processed.shape)


# ============================================
# 7. XGBOOST MODEL
# ============================================

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

model.fit(X_train_processed, y_train)


# ============================================
# 8. PREDICTIONS
# ============================================

y_pred = model.predict(X_test_processed)
y_prob = model.predict_proba(X_test_processed)[:, 1]


# ============================================
# 9. EVALUATION
# ============================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)


print("\n============================================")
print("XGBOOST - MODEL B")
print("============================================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)


# ============================================
# 10. SAVE MODEL
# ============================================

joblib.dump(
    model,
    "../models/xgboost_model_b.pkl"
)

print("\nXGBoost model saved successfully!")