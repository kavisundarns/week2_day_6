# Week 2 - Weekly Assessment
## Bank Loan Machine Learning Project

Author: Kavisundar N S

## 1. Problem Statement

Predict loan defaults, estimate loan amounts and
segment bank customers using machine learning.

## 2. Dataset

Synthetic bank loan dataset containing 3000 records.

Training: 1800
Validation: 600
Testing: 600

## 3. Task 1

Demonstrated data splitting, decision tree overfitting,
five-fold cross-validation and data leakage.

## 4. Task 2

Implemented missing value imputation, categorical
encoding, feature engineering and reusable pipelines.

## 5. Task 3

Trained Logistic Regression, Decision Tree, Random Forest,
XGBoost, Linear Regression, Ridge, Lasso and K-Means.

## 6. Task 4

Applied classification metrics, ROC analysis,
threshold optimization and hyperparameter tuning.

## 7. Hyperparameter Tuning

Random Forest GridSearchCV AUC:
0.7665

XGBoost RandomizedSearchCV AUC:
0.7710

## 8. Final Classification Results

Selected Model: Logistic Regression

Decision Threshold: 0.4127

Validation Recall at Selected Threshold:
0.7837

Validation Precision at Selected Threshold:
0.6842

Final Test Accuracy: 0.6983

Final Test Precision: 0.6583

Final Test Recall: 0.7447

Final Test F1: 0.6988

Final Test ROC-AUC: 0.7737

## 9. Regression Validation Results

Best Regression Model: Lasso

MAE: 344083.99

RMSE: 402356.78

R2: -0.0023

Mean Baseline MAE: 344057.06

Mean Baseline RMSE: 401905.21

Mean Baseline R2: -0.0001

## 10. Limitations

The dataset is synthetic and does not represent
real-world lending outcomes.

Loan amounts were randomly generated, limiting
regression predictability.

The 75% recall target was selected using validation
data and is not guaranteed on unseen data.

No model is approved for real lending decisions.

## 11. Recommendations

Validate models using representative real-world data.
Assess fairness, calibration and business costs.
Monitor performance and data drift before deployment.

## 12. Conclusion

The assessment demonstrates the complete machine
learning workflow, including preprocessing, model
training, evaluation, tuning and held-out testing.