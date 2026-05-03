# 💻 Laptop Price Prediction in Tanzanian Shillings (TSh)

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📌 Project Overview

This project aims to build a robust machine learning model to predict laptop prices in **Tanzanian Shillings (TSh)**. Leveraging a dataset of 1,275 laptops with various specifications, we perform extensive data cleaning, exploratory data analysis (EDA), feature engineering, and evaluate multiple regression models to find the most accurate and generalizable predictor.

The final model helps estimate the fair market price of a laptop based on its technical specifications, which can be useful for buyers, sellers, and retailers in the Tanzanian market.

**Key Achievement:** A tuned **Gradient Boosting Regressor** achieved an **R² score of 0.891** on the test set, with a Mean Absolute Error (MAE) of approximately **389,918 TSh**.

## ✨ Key Features

- **Data Preprocessing:** Handled missing values, removed outliers, and performed feature encoding.
- **Feature Engineering:** Converted target variable from Euros to Tanzanian Shillings (1 Euro = 2900 TSh).
- **Exploratory Data Analysis (EDA):** Utilized visualizations (box plots, heatmaps) to understand data distributions and correlations.
- **Model Benchmarking:** Compared 12+ regression models including Linear Regression, KNN, Decision Trees, Random Forest, XGBoost, and Gradient Boosting.
- **Hyperparameter Tuning:** Optimized the best-performing model using `GridSearchCV` and `RandomizedSearchCV`.
- **Interactive Prediction:** Includes a script for users to input laptop specs and get a real-time price prediction.

## 📊 Dataset

The dataset contains 1,275 entries of laptops with 24 features. After preprocessing (outlier removal), 1,200 samples were used for modeling.

**Key Features:**
- `Company`, `Product`, `TypeName` (e.g., Ultrabook, Gaming, Notebook)
- `Inches`, `Ram`, `Weight`, `OS`
- `Screen_Resolution`, `CPU_freq`, `CPU_model`
- `PrimaryStorage` (size), `PrimaryStorageType` (e.g., SSD, HDD)
- `GPU_company`, `GPU_model`
- `Price_euros` (original price)

**Target Variable:** `Price_Tsh` = Price\_euros * 2900

## 🧹 Data Preprocessing

1.  **Handling Missing Values:** Verified no missing values in the final dataset.
2.  **Outlier Treatment:** Removed outliers from the `Weight` and `Price_Tsh` columns using the IQR method to improve model generalization.
3.  **Feature Encoding:** Used `LabelEncoder` to convert all categorical features into numerical format for model compatibility.
4.  **Feature Scaling:** Applied `StandardScaler` to normalize numerical features, ensuring all features contribute equally to the model.
5.  **Train-Validation-Test Split:** The data was split into 70% training, 15% validation, and 15% testing sets.

## 📈 Model Performance Summary

Multiple regression models were trained and evaluated. The top-performing models are summarized below:

| Model | Train R² | Val R² | Test R² | Test MAE (TSh) | Test MAPE (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting (Grid Search)** | 0.972 | 0.858 | **0.891** | **389,918** | **14.66** |
| XGBoost | 0.991 | 0.858 | 0.879 | 392,669 | 14.12 |
| Random Forest | 0.974 | 0.829 | 0.858 | 428,319 | 15.27 |
| ADA Boost | 0.982 | 0.800 | 0.879 | 401,572 | 15.12 |
| Simple Linear Regression | 0.663 | 0.641 | 0.642 | 703,546 | 25.82 |
| KNN | 0.997 | 0.623 | 0.756 | 538,816 | 20.06 |

**Why Gradient Boosting?**
While models like KNN and Decision Trees overfit the training data, Gradient Boosting provides the best balance between high accuracy and strong generalization to unseen data (test set). After hyperparameter tuning with GridSearchCV, its performance on the test set improved further.

## 🚀 How to Use the Prediction Model

You can use the final saved model (`finalized_model.sav`) to make predictions.

### Prerequisites

- Python 3.8+
- Install required libraries:

```bash
pip install numpy pandas scikit-learn xgboost streamlit pillow
