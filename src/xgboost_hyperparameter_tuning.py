import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from xgboost import XGBClassifier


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
# 2. TRAIN-TEST SPLIT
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
# 4. LOAD PREPROCESSOR
# ============================================

preprocessor = joblib.load(
    "../models/model_b_preprocessor.pkl"
)

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\n============================================")
print("XGBOOST HYPERPARAMETER TUNING - MODEL B")
print("============================================")

print("Processed training data:", X_train_processed.shape)
print("Processed testing data :", X_test_processed.shape)


# ============================================
# 5. BASE XGBOOST MODEL
# ============================================

xgb_model = XGBClassifier(
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)


# ============================================
# 6. PARAMETER GRID
# ============================================

param_grid = {
    "n_estimators": [200, 300, 400],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.8],
    "colsample_bytree": [0.8]
}


# ============================================
# 7. GRID SEARCH
# ============================================

grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    scoring="f1",
    cv=3,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(
    X_train_processed,
    y_train
)


# ============================================
# 8. BEST PARAMETERS
# ============================================

best_model = grid_search.best_estimator_

print("\n============================================")
print("BEST PARAMETERS")
print("============================================")

print(grid_search.best_params_)

print("\nBest Cross-Validation F1:")
print(round(grid_search.best_score_, 4))


# ============================================
# 9. TEST SET EVALUATION
# ============================================

y_probability = best_model.predict_proba(
    X_test_processed
)[:, 1]

y_pred = (
    y_probability >= 0.50
).astype(int)


accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

cm = confusion_matrix(
    y_test,
    y_pred
)


# ============================================
# 10. PRINT RESULTS
# ============================================

print("\n============================================")
print("TUNED XGBOOST TEST RESULTS")
print("============================================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)


# ============================================
# 11. SAVE MODEL
# ============================================

joblib.dump(
    best_model,
    "../models/xgboost_tuned_model_b.pkl"
)

print("\nTuned XGBoost model saved successfully!")

print(
    "Saved file: ../models/xgboost_tuned_model_b.pkl"
)