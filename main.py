import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
DATA_PATH = "healthcare_dataset.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print("\n========== HEALTHCARE DATASET ==========")
print("Dataset shape:", df.shape)
print("\nFirst 5 records:")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

# --------------------------------------------------
# 2. Data cleaning
# --------------------------------------------------
df.columns = df.columns.str.strip()
df["Date of Admission"] = pd.to_datetime(
    df["Date of Admission"], errors="coerce"
)
df["Discharge Date"] = pd.to_datetime(
    df["Discharge Date"], errors="coerce"
)

# Create admission month for trend analysis
df["Admission Month"] = df["Date of Admission"].dt.to_period("M").astype(str)

# --------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# --------------------------------------------------
print("\n========== PATIENT TRENDS ==========")
print("Total patients:", len(df))
print("\nDisease-wise patient count:")
print(df["Medical Condition"].value_counts())

print("\nGender-wise patient count:")
print(df["Gender"].value_counts())

print("\nAdmission type count:")
print(df["Admission Type"].value_counts())

print("\nTest result count:")
print(df["Test Results"].value_counts())

# Chart 1: Disease distribution
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Medical Condition",
              order=df["Medical Condition"].value_counts().index)
plt.title("Patient Distribution by Medical Condition")
plt.xlabel("Medical Condition")
plt.ylabel("Number of Patients")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/disease_distribution.png")
plt.close()

# Chart 2: Age distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Patient Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/age_distribution.png")
plt.close()

# Chart 3: Admission type
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Admission Type",
              order=df["Admission Type"].value_counts().index)
plt.title("Patients by Admission Type")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/admission_type.png")
plt.close()

# Chart 4: Monthly admissions
monthly = (
    df.dropna(subset=["Date of Admission"])
      .set_index("Date of Admission")
      .resample("MS")
      .size()
)
plt.figure(figsize=(12, 5))
monthly.plot()
plt.title("Monthly Patient Admissions")
plt.xlabel("Month")
plt.ylabel("Number of Admissions")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/monthly_admissions.png")
plt.close()

# Chart 5: Test results
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Test Results",
              order=df["Test Results"].value_counts().index)
plt.title("Patient Test Result Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/test_results.png")
plt.close()

# --------------------------------------------------
# 4. Logistic Regression
# Goal: Predict Normal or Abnormal test result.
# Inconclusive records are excluded from this binary task.
# --------------------------------------------------
model_df = df[df["Test Results"].isin(["Normal", "Abnormal"])].copy()

features = [
    "Age", "Gender", "Blood Type", "Medical Condition",
    "Admission Type", "Medication", "Billing Amount"
]
target = "Test Results"

X = model_df[features]
y = model_df[target]

categorical_features = [
    "Gender", "Blood Type", "Medical Condition",
    "Admission Type", "Medication"
]
numeric_features = ["Age", "Billing Amount"]

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print("\nClassification report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=["Normal", "Abnormal"])
display = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["Normal", "Abnormal"]
)
display.plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")
plt.close()

print("\nCharts saved in the 'outputs' folder.")
print("Project completed successfully.")
