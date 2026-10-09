import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt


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
# 2. MODEL B FEATURES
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

X = X[model_b_features]


# ============================================
# 3. TRAIN-TEST SPLIT
# ============================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================
# 4. LOAD PREPROCESSOR + BASELINE XGBOOST
# ============================================

preprocessor = joblib.load(
    "../models/model_b_preprocessor.pkl"
)

model = joblib.load(
    "../models/xgboost_model_b.pkl"
)


# ============================================
# 5. PREPROCESS DATA
# ============================================

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)


print("\n============================================")
print("SHAP ANALYSIS - XGBOOST MODEL B")
print("============================================")

print(
    "Processed training data:",
    X_train_processed.shape
)

print(
    "Processed testing data :",
    X_test_processed.shape
)


# ============================================
# 6. GET FEATURE NAMES
# ============================================

feature_names = preprocessor.get_feature_names_out()

print(
    "\nTotal processed features:",
    len(feature_names)
)


# ============================================
# 7. CREATE SHAP EXPLAINER
# ============================================

explainer = shap.TreeExplainer(model)


# ============================================
# 8. CALCULATE SHAP VALUES
# ============================================

# Use test set for explanation
shap_values = explainer.shap_values(
    X_test_processed
)


print(
    "SHAP values calculated successfully!"
)


# ============================================
# 9. GLOBAL FEATURE IMPORTANCE
# ============================================

mean_abs_shap = (
    abs(shap_values)
    .mean(axis=0)
)

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs_shap
})

feature_importance = feature_importance.sort_values(
    by="mean_abs_shap",
    ascending=False
)

print("\n============================================")
print("TOP 20 FEATURES BY SHAP IMPORTANCE")
print("============================================")

print(
    feature_importance.head(20).to_string(
        index=False
    )
)


# ============================================
# 10. SAVE FEATURE IMPORTANCE
# ============================================

feature_importance.to_csv(
    "../results/xgboost_shap_feature_importance.csv",
    index=False
)

print(
    "\nSHAP feature importance saved successfully!"
)


# ============================================
# 11. SHAP SUMMARY PLOT
# ============================================

plt.figure()

shap.summary_plot(
    shap_values,
    X_test_processed,
    feature_names=feature_names,
    show=False
)

plt.tight_layout()

plt.savefig(
    "../results/xgboost_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "SHAP summary plot saved successfully!"
)

print(
    "Saved: ../results/xgboost_shap_summary.png"
)

print("\n============================================")
print("SHAP GLOBAL ANALYSIS COMPLETED")
print("============================================")