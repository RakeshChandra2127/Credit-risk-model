# Credit Risk Modeling

An end-to-end credit risk assessment project and **Streamlit** web application that predicts a borrower's **probability of default**, computes a **credit score (300–900)**, and assigns a **risk rating** using a tuned **XGBoost** classifier.

---

## Overview

Financial institutions rely on credit risk models to assess whether a loan applicant is likely to repay or default. This project covers:

1. **Data Exploration & Cleaning** — Combining bureau, customer, and loan datasets (`50,000` records, `32` merged features) and cleaning missing values, inconsistencies, and outliers (resulting in `49,424` cleaned records).
2. **Model Training & Tuning** — Addressing class imbalance (~10% defaults vs. ~90% non-defaults) with under-sampling and SMOTE over-sampling, comparing Logistic Regression, Random Forest, and XGBoost, and tuning hyperparameters with **Optuna**.
3. **Model Explainability** — Interpreting global and local predictions with **SHAP** and **LIME** (documented in the evaluation report).
4. **Interactive Web App** — Serving real-time default probability, credit score, and risk rating predictions through **Streamlit**.

---

## Project Structure

```text
Credit-risk-model/
├── main.py                                          # Streamlit web application
├── utils.py                                         # Model loader, preprocessing & scoring utilities
├── Lauki Finance.JPG                                # Sidebar logo image
├── requirements.txt                                 # Python dependencies
├── model/
│   ├── model_data.pkl                               # Serialized dict (XGBClassifier, StandardScaler, feature lists)
│   └── tuned_hyperparameters.txt                    # Optuna-tuned XGBoost hyperparameters
├── notebooks/
│   ├── Data_Exploration_and_Familiarization.ipynb   # Initial loading, merging & categorical exploration
│   ├── Data_Cleaning_and_Exploratory_Data_Analysis_(EDA).ipynb  # Cleaning, outlier handling & EDA
│   └── Feature_Engineering_and_Model_Building.ipynb # Placeholder (currently empty)
├── project summary/
│   ├── Model Evaluation and Selection Report.pdf    # Detailed evaluation, SHAP/LIME & decile analysis
│   └── Credit Risk Modeling.pptx                    # Project summary presentation
├── LICENSE                                          # MIT License
└── README.md
```

---

## Model Summary

### Selected Model
**XGBoost (`XGBClassifier`)** trained with **random under-sampling** and tuned with **Optuna**.

### Tuned Hyperparameters (`model/tuned_hyperparameters.txt`)

| Parameter | Value |
| --- | --- |
| `eta` | `0.03962` |
| `max_depth` | `3` |
| `subsample` | `0.62724` |
| `colsample_bytree` | `0.71369` |
| `n_estimators` | `388` |

### Evaluation Comparison (from `Model Evaluation and Selection Report.pdf`)

| Model | KS Statistic (%) | AUC | Gini Coefficient |
| --- | :---: | :---: | :---: |
| **XGBoost (Under-Sampling, Optuna)** — *Selected* | **86.87** | **0.9863** | **0.9726** |
| XGBoost (Under-Sampling, Best) | 86.67 | 0.9857 | 0.9715 |
| Logistic Regression (Under-Sampling, Best) | 86.25 | 0.9833 | 0.9666 |
| Logistic Regression (Over-Sampling, Best) | 86.25 | 0.9833 | 0.9665 |
| Logistic Regression (Optuna, Under-Sampling) | 86.25 | 0.9833 | 0.9666 |
| XGBoost (Under-Sampling, Standard) | 86.25 | 0.9824 | 0.9648 |
| Logistic Regression (Over-Sampling, Standard) | 86.25 | 0.9833 | 0.9665 |
| Logistic Regression (Under-Sampling, Standard) | 86.25 | 0.9832 | 0.9664 |

**Top Risk Drivers (SHAP Analysis):**
1. `credit_utilization_ratio`
2. `dmtlm` (delinquency months to loan months ratio)
3. `lti` (loan-to-income ratio)

---

## Features & Credit Scoring

The serialized `model/model_data.pkl` artifact bundles the trained `XGBClassifier`, a `StandardScaler`, the scaled columns, and the exact feature ordering expected at inference.

**Model Input Features (15):**
- **Scaled numerical (9):** `age`, `avg_dpd_per_dm`, `credit_utilization_ratio`, `dmtlm`, `income`, `loan_amount`, `lti` (`loan_amount / income`), `total_loan_months`, `loan_tenure_months`
- **One-hot encoded categorical (6):** `loan_purpose_Education`, `loan_purpose_Home`, `loan_purpose_Personal` *(reference: `Auto`)*, `loan_type_Unsecured` *(reference: `Secured`)*, `residence_type_Owned`, `residence_type_Rented` *(reference: `Mortgage`)*

**Credit Score Formula (`utils.py`):**

$$\text{Credit Score} = 300 + (1 - P(\text{default})) \times 600$$

| Score Range | Rating | App Risk Assessment |
| :---: | --- | --- |
| 300 – 499 | **Poor** | High-risk profile |
| 500 – 649 | **Average** | High-risk profile |
| 650 – 749 | **Good** | Low-risk profile |
| 750 – 900 | **Excellent** | Low-risk profile |

---

## Tech Stack

- **Language:** Python
- **Web App:** Streamlit
- **Data Processing:** NumPy, Pandas
- **Modeling & Preprocessing:** Scikit-learn, XGBoost, SciPy, Joblib
- **Optimization & Explainability (in report):** Optuna, SHAP, LIME, SMOTE

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/RakeshChandra2127/Credit-risk-model.git
cd Credit-risk-model
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install streamlit pandas
```

> **Note:** `streamlit` and `pandas` are imported by `main.py` and `utils.py` but are not currently listed in `requirements.txt`. Also note that the bundled `StandardScaler` in `model/model_data.pkl` was serialized with `scikit-learn 1.5.2`.

### 3. Run the Streamlit app

```bash
streamlit run main.py
```

The app will open in your browser (default: `http://localhost:8501`).

### 4. Using the App

1. Enter **Customer Details** (`Age`, `Income (Annual)`, `Loan Amount`). The **Loan-to-Income Ratio (LTI)** updates automatically.
2. Adjust **Loan Details** (`Loan Tenure`, `Avg DPD`, `DMTLM`), **Credit Utilization (%)**, **Total Loan Months**, and **Loan Purpose**.
3. Select **Loan Type** and **Residence Type**.
4. Click **Calculate Risk** to view the predicted default probability, credit score, and rating.

---

## Future Improvements

- Add monitoring and periodic retraining pipelines to handle data drift
- Stress-test the model on newer data and evaluate hybrid sampling strategies
- Include macroeconomic indicators as additional features
- Populate `Feature_Engineering_and_Model_Building.ipynb` with the full training pipeline
- Surface live SHAP/LIME explanations directly inside the Streamlit UI

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

## Author

**Rakesh Chandra Behera** — [@RakeshChandra2127](https://github.com/RakeshChandra2127)
