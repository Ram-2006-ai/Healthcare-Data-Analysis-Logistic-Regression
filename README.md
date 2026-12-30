# Healthcare Data Analysis – Patient Trends and Disease Patterns

## Project overview
This beginner-friendly Python project analyzes 55,500 healthcare records and trains a Logistic Regression model to classify test results as Normal or Abnormal.

**Important:** Inconclusive records are excluded from the binary classification model. This is an educational analysis project, not a medical diagnostic tool.

## Requirements
- Python 3.10 or newer
- Visual Studio Code
- Python extension for VS Code

## Run in VS Code (Windows)

1. Extract this project ZIP.
2. Open the extracted `Healthcare_Data_Analysis_Logistic_Regression` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   `py -m venv .venv`

5. Activate it in PowerShell:

   `.\.venv\Scripts\Activate.ps1`

   If PowerShell blocks activation, run:

   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

   Then activate again.

6. Install packages:

   `python -m pip install -r requirements.txt`

7. Run:

   `python main.py`

## Output
The program prints dataset details, disease counts, admission patterns, and Logistic Regression evaluation metrics. It saves charts in the `outputs` folder:
- disease_distribution.png
- age_distribution.png
- admission_type.png
- monthly_admissions.png
- test_results.png
- confusion_matrix.png

## Model details
- Algorithm: Logistic Regression
- Target: Test Results (Normal / Abnormal)
- Excluded target category: Inconclusive
- Train/test split: 80% / 20%
- Categorical fields: one-hot encoded
- Numeric fields: median imputation and standard scaling

The model's accuracy is an evaluation result on this dataset only. It should not be interpreted as clinical performance.
