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

feature_names = preprocessor.get_feature_names_out()


# ============================================
# 6. SHAP EXPLAINER
# ============================================

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_test_processed
)

probabilities = model.predict_proba(
    X_test_processed
)[:, 1]


# ============================================
# 7. FIND HIGH-RISK AND LOW-RISK STUDENTS
# ============================================

high_risk_index = probabilities.argmax()
low_risk_index = probabilities.argmin()

high_risk_probability = probabilities[
    high_risk_index
]

low_risk_probability = probabilities[
    low_risk_index
]


# ============================================
# 8. FUNCTION FOR LOCAL EXPLANATION
# ============================================

def show_local_explanation(
    index,
    probability,
    title
):

    print("\n")
    print("============================================")
    print(title)
    print("============================================")

    print(
        f"Test sample index: {index}"
    )

    print(
        f"Actual target: {y_test.iloc[index]}"
    )

    print(
        f"Dropout probability: {probability:.4f}"
    )

    print(
        f"Dropout probability: {probability * 100:.2f}%"
    )

    # Get SHAP values for this student
    student_shap = shap_values[index]

    explanation = pd.DataFrame({
        "processed_feature": feature_names,
        "shap_value": student_shap
    })

    # Positive SHAP = pushes toward dropout
    # Negative SHAP = pushes away from dropout

    positive = (
        explanation[
            explanation["shap_value"] > 0
        ]
        .sort_values(
            by="shap_value",
            ascending=False
        )
        .head(10)
    )

    negative = (
        explanation[
            explanation["shap_value"] < 0
        ]
        .sort_values(
            by="shap_value",
            ascending=True
        )
        .head(10)
    )

    print("\nTOP FACTORS INCREASING DROPOUT RISK")
    print("--------------------------------------------")

    print(
        positive.to_string(
            index=False
        )
    )

    print("\nTOP FACTORS DECREASING DROPOUT RISK")
    print("--------------------------------------------")

    print(
        negative.to_string(
            index=False
        )
    )

    return positive, negative


# ============================================
# 9. HIGH-RISK EXPLANATION
# ============================================

high_positive, high_negative = (
    show_local_explanation(
        high_risk_index,
        high_risk_probability,
        "HIGH-RISK STUDENT LOCAL SHAP EXPLANATION"
    )
)


# ============================================
# 10. LOW-RISK EXPLANATION
# ============================================

low_positive, low_negative = (
    show_local_explanation(
        low_risk_index,
        low_risk_probability,
        "LOW-RISK STUDENT LOCAL SHAP EXPLANATION"
    )
)


# ============================================
# 11. SAVE LOCAL RESULTS
# ============================================

high_positive.to_csv(
    "../results/shap_high_risk_positive_factors.csv",
    index=False
)

high_negative.to_csv(
    "../results/shap_high_risk_negative_factors.csv",
    index=False
)

low_positive.to_csv(
    "../results/shap_low_risk_positive_factors.csv",
    index=False
)

low_negative.to_csv(
    "../results/shap_low_risk_negative_factors.csv",
    index=False
)


print("\n============================================")
print("LOCAL SHAP ANALYSIS COMPLETED")
print("============================================")

print(
    "High-risk probability:",
    f"{high_risk_probability * 100:.2f}%"
)

print(
    "Low-risk probability:",
    f"{low_risk_probability * 100:.2f}%"
)

print("\nLocal SHAP files saved successfully!")