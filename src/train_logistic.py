import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ============================================
# STEP 4.1 - LOAD DATA
# ============================================

df = pd.read_csv("../data/data.csv")

# Target transformation
target_mapping = {
    "Dropout": 1,
    "Graduate": 0,
    "Enrolled": 0
}

df["Target_binary"] = df["Target"].map(target_mapping)

X = df.drop(columns=["Target", "Target_binary"])
y = df["Target_binary"]


# ============================================
# TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================
# MODEL B FEATURES
# ============================================

categorical_features = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance\t",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International"
]

numerical_base = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Unemployment rate",
    "Inflation rate",
    "GDP"
]

semester_1_features = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)"
]

model_b_features = (
    categorical_features
    + numerical_base
    + semester_1_features
)


# ============================================
# LOAD MODEL B PREPROCESSOR
# ============================================

preprocessor = joblib.load(
    "../models/model_b_preprocessor.pkl"
)

X_train_b = X_train[model_b_features]
X_test_b = X_test[model_b_features]

X_train_processed = preprocessor.transform(X_train_b)
X_test_processed = preprocessor.transform(X_test_b)

print("Processed training data:", X_train_processed.shape)
print("Processed testing data:", X_test_processed.shape)


# ============================================
# LOGISTIC REGRESSION
# ============================================

model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

model.fit(
    X_train_processed,
    y_train
)


# ============================================
# PREDICTION
# ============================================

y_pred = model.predict(X_test_processed)

y_probability = model.predict_proba(
    X_test_processed
)[:, 1]


# ============================================
# EVALUATION
# ============================================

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
# PRINT RESULTS
# ============================================

print("\n============================================")
print("LOGISTIC REGRESSION - MODEL B")
print("============================================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)


# ============================================
# SAVE MODEL
# ============================================

joblib.dump(
    model,
    "../models/logistic_regression_model_b.pkl"
)

print("\nLogistic Regression model saved successfully!")