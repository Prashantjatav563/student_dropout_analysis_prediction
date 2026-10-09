import pandas as pd

import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load dataset
df = pd.read_csv("../data/data.csv")

# Basic information
print("Dataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nTarget Distribution:")
print(df["Target"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum().sum())

# Target transformation

target_mapping = {
    "Dropout": 1,
    "Graduate": 0,
    "Enrolled": 0
}

df["Target_binary"] = df["Target"].map(target_mapping)

print("\nBinary Target Distribution:")
print(df["Target_binary"].value_counts())

print("\nTarget Mapping Check:")
print(df[["Target", "Target_binary"]].drop_duplicates())

# Train-Test Split

from sklearn.model_selection import train_test_split

# Features
X = df.drop(columns=["Target", "Target_binary"])

# Target
y = df["Target_binary"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain-Test Split:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

# ============================================
# STEP 3.6 - FEATURE SETS
# ============================================

# Categorical features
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


# Numerical features available before semester performance
numerical_base = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Unemployment rate",
    "Inflation rate",
    "GDP"
]


# First semester features
semester_1_features = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)"
]


# Second semester features
semester_2_features = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)"
]


# ============================================
# MODEL A
# Admission-Time
# ============================================

model_a_features = (
    categorical_features
    + numerical_base
)


# ============================================
# MODEL B
# First-Semester Early Warning
# ============================================

model_b_features = (
    categorical_features
    + numerical_base
    + semester_1_features
)


# ============================================
# MODEL C
# Full Information Benchmark
# ============================================

model_c_features = (
    categorical_features
    + numerical_base
    + semester_1_features
    + semester_2_features
)


# Print feature counts
print("\nFeature Set Sizes:")

print("Model A:", len(model_a_features))
print("Model B:", len(model_b_features))
print("Model C:", len(model_c_features))

# ============================================
# STEP 3.7 - PREPROCESSING
# ============================================

def create_preprocessor(numerical_features):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_features
            )
        ]
    )

    return preprocessor

# Model A preprocessing

model_a_preprocessor = create_preprocessor(
    numerical_base
)

X_train_a = X_train[model_a_features]
X_test_a = X_test[model_a_features]

X_train_a_processed = model_a_preprocessor.fit_transform(X_train_a)
X_test_a_processed = model_a_preprocessor.transform(X_test_a)

print("\nModel A:")
print("Before preprocessing:", X_train_a.shape)
print("After preprocessing:", X_train_a_processed.shape)

# Model B preprocessing

model_b_preprocessor = create_preprocessor(
    numerical_base + semester_1_features
)

X_train_b = X_train[model_b_features]
X_test_b = X_test[model_b_features]

X_train_b_processed = model_b_preprocessor.fit_transform(X_train_b)
X_test_b_processed = model_b_preprocessor.transform(X_test_b)

print("\nModel B:")
print("Before preprocessing:", X_train_b.shape)
print("After preprocessing:", X_train_b_processed.shape)

# Model C preprocessing

model_c_preprocessor = create_preprocessor(
    numerical_base + semester_1_features + semester_2_features
)

X_train_c = X_train[model_c_features]
X_test_c = X_test[model_c_features]

X_train_c_processed = model_c_preprocessor.fit_transform(X_train_c)
X_test_c_processed = model_c_preprocessor.transform(X_test_c)

print("\nModel C:")
print("Before preprocessing:", X_train_c.shape)
print("After preprocessing:", X_train_c_processed.shape)

# ============================================
# STEP 3.8 - SAVE PREPROCESSORS
# ============================================

joblib.dump(
    model_a_preprocessor,
    "../models/model_a_preprocessor.pkl"
)

joblib.dump(
    model_b_preprocessor,
    "../models/model_b_preprocessor.pkl"
)

joblib.dump(
    model_c_preprocessor,
    "../models/model_c_preprocessor.pkl"
)

print("\nPreprocessors saved successfully!")

# ============================================
# STEP 3.9 - VERIFY SAVED PREPROCESSORS
# ============================================

loaded_model_a = joblib.load("../models/model_a_preprocessor.pkl")
loaded_model_b = joblib.load("../models/model_b_preprocessor.pkl")
loaded_model_c = joblib.load("../models/model_c_preprocessor.pkl")

print("\nSaved Preprocessors Verification:")

print(
    "Model A:",
    type(loaded_model_a).__name__,
    "-> Loaded Successfully"
)

print(
    "Model B:",
    type(loaded_model_b).__name__,
    "-> Loaded Successfully"
)

print(
    "Model C:",
    type(loaded_model_c).__name__,
    "-> Loaded Successfully"
)

print("\nPHASE 3 PREPROCESSING COMPLETED SUCCESSFULLY!")