# CodeAlpha_DiseasePrediction

Completed as part of the **CodeAlpha Machine Learning Internship** (Task 4: Disease Prediction from Medical Data).

A multi-disease risk checker that predicts **Breast Cancer, Diabetes and Heart Disease** from patient data and explains *why* a patient is high risk using SHAP.

## Live Demo
[Try the app](YOUR_APP_LINK)

## What it does
- Trains and compares 4 algorithms (Logistic Regression, SVM, Random Forest, XGBoost) on 3 UCI datasets
- Evaluates with cross-validation, ROC-AUC, precision, recall, F1 and confusion matrix
- Explains predictions with SHAP (which measurements push a patient toward high risk)
- Streamlit web app where you choose a disease, enter values and get a risk percentage

## Results
| Disease | Best model | CV accuracy | ROC-AUC |
|---|---|---|---|
| Breast Cancer | Logistic Regression | ~0.98 | ~0.995 |
| Diabetes | Logistic Regression | ~0.78 | ~0.82 |
| Heart Disease | SVM / Logistic Regression | ~0.83 | ~0.90 |

![Model comparison](model_comparison.png)

## Files
- `disease_prediction.ipynb`: full analysis notebook
- `app.py`: Streamlit app
- `disease_models.joblib`: trained models used by the app
- `all_diseases_comparison.csv`: results table

## Tech stack
Python, scikit-learn, XGBoost, SHAP, Streamlit, pandas, matplotlib

*For learning purposes only. Not medical advice.*
