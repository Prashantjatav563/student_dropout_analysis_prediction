import pandas as pd
import joblib
import shap

from sklearn.model_selection import train_test_split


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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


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
# 5. PREPROCESS TEST DATA
# ============================================

X_test_processed = preprocessor.transform(X_test)


# ============================================
# 6. GET PROCESSED FEATURE NAMES
# ============================================

processed_feature_names = (
    preprocessor.get_feature_names_out()
)

print("\n============================================")
print("SHAP ORIGINAL FEATURE AGGREGATION")
print("============================================")

print(
    "Processed features:",
    len(processed_feature_names)
)


# ============================================
# 7. CALCULATE SHAP VALUES
# ============================================

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_test_processed
)

print("SHAP values calculated successfully!")


# ============================================
# 8. CREATE ORIGINAL FEATURE MAPPING
# ============================================

original_features = []

for feature_name in processed_feature_names:

    clean_name = feature_name

    if "__" in clean_name:
        clean_name = clean_name.split(
            "__",
            1
        )[1]

    matched_feature = None

    # Match longest feature names first
    # to avoid partial-name conflicts
    for original_feature in sorted(
        model_b_features,
        key=len,
        reverse=True
    ):

        if clean_name == original_feature:
            matched_feature = original_feature
            break

        if clean_name.startswith(
            original_feature + "_"
        ):
            matched_feature = original_feature
            break

    if matched_feature is None:
        print(
            "WARNING - Could not map:",
            feature_name
        )
        matched_feature = clean_name

    original_features.append(
        matched_feature
    )


# ============================================
# 9. CALCULATE MEAN ABSOLUTE SHAP
# ============================================

mean_abs_shap = abs(
    shap_values
).mean(axis=0)


processed_importance = pd.DataFrame({
    "processed_feature": processed_feature_names,
    "original_feature": original_features,
    "mean_abs_shap": mean_abs_shap
})


# ============================================
# 10. AGGREGATE TO ORIGINAL FEATURES
# ============================================

original_importance = (
    processed_importance
    .groupby(
        "original_feature",
        as_index=False
    )["mean_abs_shap"]
    .sum()
)

original_importance = (
    original_importance
    .sort_values(
        by="mean_abs_shap",
        ascending=False
    )
)


# ============================================
# 11. PRINT RESULTS
# ============================================

print("\n============================================")
print("ORIGINAL FEATURE-LEVEL SHAP IMPORTANCE")
print("============================================")

print(
    original_importance.to_string(
        index=False
    )
)


print("\n============================================")
print("TOP 15 ORIGINAL FEATURES")
print("============================================")

print(
    original_importance
    .head(15)
    .to_string(index=False)
)


# ============================================
# 12. SAVE RESULTS
# ============================================

original_importance.to_csv(
    "../results/xgboost_shap_original_feature_importance.csv",
    index=False
)

print(
    "\nOriginal feature SHAP importance saved!"
)

print(
    "Saved: ../results/"
    "xgboost_shap_original_feature_importance.csv"
)


# ============================================
# 13. SAVE PROCESSED → ORIGINAL MAPPING
# ============================================

processed_importance.to_csv(
    "../results/xgboost_shap_feature_mapping.csv",
    index=False
)

print(
    "Feature mapping saved!"
)

print(
    "Saved: ../results/"
    "xgboost_shap_feature_mapping.csv"
)


print("\n============================================")
print("SHAP FEATURE AGGREGATION COMPLETED")
print("============================================")