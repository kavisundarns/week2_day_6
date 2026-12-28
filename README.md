# Week 2 - Weekly Assessment
## Machine Learning - Bank Loan Prediction

**Author:** Kavisundar N S  
**Role:** Forward Deployment Engineer

## Project Overview

An end-to-end machine learning project for loan default prediction, loan amount estimation and customer segmentation using a synthetic bank loan dataset.

## Task 1 - Concepts, Splits and Leakage

- Train, validation and test split (60/20/20)
- Decision Tree overfitting analysis
- Five-fold cross-validation
- Data leakage demonstration
- Supervised and unsupervised learning concepts

## Task 2 - Preprocessing, Features and Pipeline

- SimpleImputer and KNNImputer
- OneHotEncoder and OrdinalEncoder
- Feature engineering
- StandardScaler and ColumnTransformer
- Reusable machine learning pipelines
- Model serialization using Joblib

## Task 3 - Supervised and Unsupervised Models

Classification:
- Logistic Regression
- Decision Tree
- Random Forest with OOB score
- XGBoost with early stopping

Regression:
- Linear Regression
- Ridge Regression
- Lasso Regression

Clustering:
- K-Means clustering
- Elbow curve
- Silhouette score analysis
- Customer segmentation

## Task 4 - Evaluation and Tuning

- Accuracy, Precision, Recall and F1 Score
- Confusion matrices and ROC-AUC
- Threshold optimization with minimum 75% validation recall
- Random Forest GridSearchCV
- XGBoost RandomizedSearchCV
- Regression metrics and mean baseline comparison
- Final held-out test evaluation
- Model saving and customer predictions

## Project Structure

- data/ - Datasets and generated data
- notebooks/ - Task 1 to Task 4 notebooks
- models/ - Saved machine learning models
- reports/ - Evaluation tables, charts and final report
- src/ - Reusable feature engineering and preprocessing modules
- requirements.txt - Python dependencies

## Technologies Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Joblib, Jupyter Notebook, VS Code and GitHub.

## Execution Instructions

1. Create and activate a Python virtual environment.
2. Install dependencies using `python -m pip install -r requirements.txt`.
3. Execute the notebooks sequentially from Task 1 to Task 4.
4. Review generated reports, charts and saved models.

## Limitations

The dataset is synthetic and intended for educational purposes. Model performance must not be interpreted as evidence of suitability for real-world lending decisions.

## Conclusion

This project demonstrates the complete machine learning workflow, including data preparation, preprocessing, feature engineering, model training, evaluation, hyperparameter tuning and final testing.