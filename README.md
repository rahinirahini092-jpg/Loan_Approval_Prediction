# Loan Approval Prediction

A machine learning project that predicts whether a loan application will be approved or rejected, using Logistic Regression on applicant and loan details.

## Dataset

- **File:** `loan_data ML Model.csv`
- **Size:** 45,000 rows, 14 columns, no missing values, no duplicates
- **Target:** `loan_status` (0 = Rejected, 1 = Approved)
- **Class balance:** 35,000 rejected vs 10,000 approved (imbalanced)

| Column | Description |
|---|---|
| `person_age` | Applicant age |
| `person_gender` | Gender |
| `person_education` | Education level |
| `person_income` | Annual income |
| `person_emp_exp` | Years of employment experience |
| `person_home_ownership` | RENT / OWN / MORTGAGE / OTHER |
| `loan_amnt` | Loan amount requested |
| `loan_intent` | Purpose of loan (education, medical, personal, venture, home improvement, ...) |
| `loan_int_rate` | Interest rate |
| `loan_percent_income` | Loan amount as a fraction of income |
| `cb_person_cred_hist_length` | Credit history length |
| `credit_score` | Credit score |
| `previous_loan_defaults_on_file` | Yes / No |
| `loan_status` | Target label |

## Workflow

1. **Load and inspect** the data (shape, dtypes, nulls, duplicates, summary statistics).
2. **Exploratory analysis** using seaborn/matplotlib:
   - Class distribution of `loan_status`
   - Income and credit score vs loan status (boxplots)
   - Loan amount distribution
   - Correlation heatmap of numeric features
3. **Preprocessing**
   - Separate features (`X`) and target (`y`)
   - One-hot encode the 5 categorical columns with `pd.get_dummies(drop_first=True)`, giving 22 features
   - Stratified 80/20 train/test split (`random_state=42`)
   - Standardize features with `StandardScaler` (fit on train only)
4. **Model:** `LogisticRegression(max_iter=1000)`
5. **Evaluation** on the 9,000-row test set.
6. **Save** the trained model and scaler with `joblib`.

## Results

| Metric | Value |
|---|---|
| Accuracy | ~89.98% |

Confusion matrix:

|  | Predicted Rejected | Predicted Approved |
|---|---|---|
| **Actual Rejected** | 6601 | 399 |
| **Actual Approved** | 503 | 1497 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| 0 (Rejected) | 0.93 | 0.94 | 0.94 |
| 1 (Approved) | 0.79 | 0.75 | 0.77 |

Because the classes are imbalanced, the approved class (1) is the better indicator of model quality than overall accuracy.

## Requirements

- Python 3.x
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- joblib

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## Usage

Run all cells in `loan_approval.ipynb`. This produces two files:

- `loan_approval_model.pkl` : trained Logistic Regression model
- `loan_scaler.pkl` : fitted StandardScaler

Predicting on a new applicant:

```python
import joblib

model = joblib.load("loan_approval_model.pkl")
scaler = joblib.load("loan_scaler.pkl")

# new_customer must be a DataFrame with the same 22 encoded columns
# (and the same column order) used during training
new_scaled = scaler.transform(new_customer)

prediction = model.predict(new_scaled)[0]
proba = model.predict_proba(new_scaled)[0]

print("Approved" if prediction == 1 else "Rejected")
print(f"Rejected: {proba[0]:.2%} | Approved: {proba[1]:.2%}")
```

Note: raw applicant data must go through the same one-hot encoding (`drop_first=True`) before scaling, and missing dummy columns must be filled with 0 so the column set matches training.

## Known Limitations and Next Steps

- **Outliers are not handled.** The data contains implausible values (e.g. age up to 144, employment experience up to 125 years, income up to ~7.2M). Cleaning or capping these may improve the model.
- **Class imbalance** is not addressed. Consider `class_weight="balanced"`, SMOTE, or threshold tuning to improve recall on approved loans.
- Try other models (Random Forest, Gradient Boosting, XGBoost) and compare with cross-validation.
- Add ROC-AUC and precision-recall metrics.
- Save the full preprocessing steps (encoding + scaling) as a single scikit-learn `Pipeline` to simplify deployment.
- Possible deployment as a Streamlit or Flask app.
