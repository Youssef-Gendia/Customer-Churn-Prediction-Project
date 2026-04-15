# Customer Churn Prediction


## 📋 Overview
**Customer Churn Prediction** is a production-grade machine learning system designed to identify customers at risk of churning. By leveraging the IBM Telco Churn Dataset, the system provides actionable insights into customer behavior and predictive risk scores via a sleek, interactive Streamlit dashboard.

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
<img width="1182" height="736" alt="churn_distribution" src="https://github.com/user-attachments/assets/9db382f6-fcb9-4136-80b9-da2178fcedc1" />

### Churn_VS_Contract
Month-to-month customers churn more; long-term contracts churn less.:
<img width="1482" height="733" alt="churn_vs_contract" src="https://github.com/user-attachments/assets/f84fd6fa-1de2-4509-ae7f-41f94e85fa9d" />

### Model Comparison (ROC-AUC)
Comparison of Logistic Regression, Random Forest, and XGBoost:
<img width="1332" height="883" alt="roc_curves" src="https://github.com/user-attachments/assets/f88171b7-16dc-4bd7-8b2b-306eae985fe5" />

### Feature Importance
Identifying the primary drivers of customer churn (XGBoost):
<img width="1484" height="1033" alt="feature_importance_xgboost" src="https://github.com/user-attachments/assets/e66aa610-c284-4e97-abb0-efa98d4a7b4a" />

### Feature Importance
Identifying the primary drivers of customer churn (Random Forest):
<img width="1484" height="1033" alt="feature_importance_random_forest" src="https://github.com/user-attachments/assets/9f1f4aee-afd9-411a-b2f9-fd78c2672c9c" />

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

## 🚀 Streamlit App Demo

This project includes an interactive Streamlit application that allows users to predict customer churn in real time.

### 🔹 Features
- Upload customer dataset or enter data manually  
- Instant churn prediction (Yes / No)  
- Probability score for each prediction  
- Clean and user-friendly interface  

<img width="1897" height="905" alt="app demo" src="https://github.com/user-attachments/assets/c6edfe4b-fb1c-49da-9f10-363c0b1ebbaa" />

                                            ----------------------------------------------
<img width="1886" height="901" alt="app demo (2)" src="https://github.com/user-attachments/assets/42319884-6ed9-4dcd-af35-37eb95fddfb7" />

                                            ----------------------------------------------
<img width="1893" height="905" alt="app demo (3)" src="https://github.com/user-attachments/assets/52778d59-b3b8-4d9b-a988-2560a54db030" />

---

## 📬 Contact Me

Feel free to reach out for collaboration or opportunities:

- 📧 Email: youssefgendia4@gmail.com 
- 📱 Phone: +20 1027793976 
- 💼 LinkedIn: www.linkedin.com/in/
youssef-gendia-562994349
 

Let’s connect and build something impactful 🚀


