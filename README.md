# 📊 Telecom Customer Churn Prediction
 
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/STATUS-COMPLETED-brightgreen?style=flat)

A machine learning web application that predicts whether a telecom customer is likely to churn, built with Python and Streamlit.

---

## 📌 Project Overview

Customer churn is one of the biggest challenges in the telecom industry. This project uses a **Random Forest Classifier** trained on real telecom customer data to predict churn based on demographic, service usage, and billing information — and presents it through an interactive Streamlit web app.

---

## 🧠 ML Pipeline (Google Colab)

1. **Data Loading** — IBM Telco Customer Churn dataset (7,043 rows, 21 columns)
2. **Exploratory Data Analysis** — null checks, value distributions
3. **Preprocessing** — label encoding for categorical features, feature selection
4. **Feature Scaling** — MinMaxScaler / StandardScaler
5. **Handling Imbalance** — Oversampling (SMOTE / RandomOverSampler)
6. **Model Training & Comparison:**
   - Logistic Regression
   - Decision Tree
   - AdaBoost
   - XGBoost
   - **Random Forest ✅ (Best — ~86% accuracy)**
7. **Model Export** — saved as `adh.model.sav` and `adh.scaler.sav` using `pickle`

---
## 🌐 Streamlit App Features

- **Home Page** — Project overview, workflow summary, model details
- **Prediction Page** — Input customer details across 3 sections:
  - 👤 Customer Information (gender, tenure, senior citizen, etc.)
  - 📡 Services Subscribed (internet, phone, streaming, security, etc.)
  - 💳 Billing Information (contract type, payment method, charges)
- **Real-time Output** — Churn prediction with risk percentage (Low / Medium / High)

---

## 📁 Project Structure

```
telecom-customer-churn/
│
├── app.py                        ← Streamlit web application
├── adh.model.sav                 ← Trained Random Forest model
├── adh.scaler.sav                ← Fitted scaler
├── project1_due_12_nov.ipynb     ← Google Colab training notebook
├── requirements.txt              ← Python dependencies
├── .gitignore                    ← Files excluded from Git
└── README.md                     ← Project documentation
```

---

## ⚙️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/adheethii/telecom-customer-churn.git
cd telecom-customer-churn
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 📦 Dependencies

See `requirements.txt` for the full list. Key libraries:
- `streamlit` — Web app framework
- `scikit-learn` — ML models and preprocessing
- `xgboost` — XGBoost classifier
- `pandas`, `numpy` — Data handling
- `imbalanced-learn` — Oversampling for class imbalance
- `pickle` — Model serialization

---

## 📊 Dataset

**IBM Telco Customer Churn Dataset**
- 7,043 customer records
- 20 input features (demographics, services, billing)
- Target: `Churn` (Yes / No)

---

## 🏆 Model Performance (Random Forest with Oversampling)

| Metric | Class 0 (No Churn) | Class 1 (Churn) |
|---|---|---|
| Precision | 0.87 | 0.84 |
| Recall | 0.84 | 0.87 |
| F1-Score | 0.86 | 0.86 |
| **Accuracy** | **86%** | |

---

## 👩‍💻 Developed By

**Adheethi K Binu**
Machine Learning | Python | Streamlit

© 2026 · Telecom Customer Churn Prediction
