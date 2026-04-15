# ⚡ ChurnGuard AI: Enterprise Customer Churn Prediction

![Project Banner](images/project_banner.png)

## 📋 Overview
**ChurnGuard AI** is a production-grade machine learning system designed to identify customers at risk of churning. By leveraging the IBM Telco Churn Dataset, the system provides actionable insights into customer behavior and predictive risk scores via a sleek, interactive Streamlit dashboard.

The project features a full end-to-end ML pipeline, from automated data cleaning and feature engineering to model comparison (Logistic Regression, Random Forest, and XGBoost) and enterprise-level visualizations.

---

## ✨ Key Features
- **End-to-End Pipeline**: Automated data processing, cleaning, and feature engineering.
- **Model Comparison**: Trains and evaluates multiple classifiers, automatically selecting the best performer based on ROC-AUC.
- **Interactive Dashboard**: A modern Streamlit app for real-time predictions (Batch & Manual).
- **Deep Insights**: Automated generation of EDA plots and feature importance analysis.
- **Production Ready**: Modular code structure with saved model artifacts for deployment.

---

## 🛠️ Technology Stack
- **Languages**: ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
- **ML Frameworks**: ![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-1f6feb?style=for-the-badge)
- **Data & Viz**: ![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white) ![Numpy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)
- **UI**: ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Installation
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

### 3. Run the ML Pipeline
Execute the pipeline to perform EDA, train models, and save the best estimator:
```bash
python churn_pipeline.py
```

### 4. Launch the Dashboard
Start the interactive Streamlit application:
```bash
streamlit run app.py
```

---

## 📊 Model Performance & Insights

### Churn Distribution
Understanding the class balance in our dataset:
![Churn Distribution](images/churn_distribution.png)

### Model Comparison (ROC-AUC)
Comparison of Logistic Regression, Random Forest, and XGBoost:
![ROC Curves](images/roc_curves.png)

### Feature Importance
Identifying the primary drivers of customer churn (XGBoost):
![Feature Importance](images/feature_importance_xgboost.png)

---

## 📂 Project Structure
- `app.py`: Streamlit dashboard implementation with custom UI logic.
- `churn_pipeline.py`: Core ML logic including cleaning, EDA, and training.
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`: The dataset.
- `requirements.txt`: Project dependencies.
- `best_model.pkl`: Serialized best-performing model.
- `preprocessor.pkl`: Data transformation pipeline.
- `images/`: Generated plots and documentation assets.

---

## 🛡️ License
Distributed under the MIT License. See `LICENSE` for more information.

---
<p align="center">Built with ⚡ and Data Science by Antigravity</p>
