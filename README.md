# Credit Card Fraud Detection Pipeline

## Overview

This project focuses on detecting fraudulent credit card transactions using supervised machine learning techniques. Since fraud transactions are extremely rare compared to normal transactions, the dataset is highly imbalanced. To address this issue, SMOTE (Synthetic Minority Over-sampling Technique) was used before training the models.

Two classification models were developed and compared:

- Logistic Regression
- Random Forest

The models were evaluated using Precision, Recall, F1-Score, and ROC-AUC instead of relying only on Accuracy.

---

## Dataset

**Dataset:** Credit Card Fraud Detection Dataset

- Total Transactions: 284,807
- Features: 30
- Target Variable: `Class`
  - 0 → Legitimate Transaction
  - 1 → Fraudulent Transaction

Class distribution:

| Class | Count |
|---------|--------|
| Legitimate (0) | 284,315 |
| Fraud (1) | 492 |

---

## Objectives

- Detect fraudulent transactions using machine learning.
- Handle class imbalance using SMOTE.
- Train multiple classification models.
- Compare model performance.
- Select the best model based on Precision, Recall, F1-Score, and ROC-AUC.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Imbalanced-Learn (SMOTE)
- Matplotlib
- Seaborn
- VS Code

---

## Project Workflow

1. Data Loading
2. Data Exploration
3. Data Preprocessing
4. Feature Scaling
5. Train-Test Split
6. Handle Class Imbalance using SMOTE
7. Train Logistic Regression Model
8. Train Random Forest Model
9. Evaluate Models
10. Compare Results
11. Select Best Model

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Credit-Card-Fraud-Detection.git
```

Move into the project directory:

```bash
cd Credit-Card-Fraud-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Required Libraries

```python
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
```

Install manually:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
```

---

## Models Used

### Logistic Regression

A baseline classification algorithm used to detect fraudulent transactions.

### Random Forest

An ensemble learning algorithm that provided better overall performance and reduced false positives.

---

## Evaluation Metrics

Since the dataset is highly imbalanced, Accuracy was not considered the primary metric.

The following metrics were used:

- Precision
- Recall
- F1-Score
- ROC-AUC

---

## Results

### Logistic Regression

| Metric | Value |
|----------|--------|
| Precision | 0.06 |
| Recall | 0.92 |
| F1-Score | 0.11 |
| ROC-AUC | 0.9698 |

Confusion Matrix:

```
[[55406 1458]
 [    8   90]]
```

---

### Random Forest

| Metric | Value |
|----------|--------|
| Precision | 0.85 |
| Recall | 0.84 |
| F1-Score | 0.84 |

Confusion Matrix:

```
[[56849   15]
 [   16   82]]
```

---

## Model Comparison

| Metric | Logistic Regression | Random Forest |
|----------|----------|----------|
| Precision | 0.06 | 0.85 |
| Recall | 0.92 | 0.84 |
| F1-Score | 0.11 | 0.84 |
| False Positives | 1458 | 15 |

---

## Best Model

 **Random Forest**

Random Forest achieved better overall performance by maintaining high recall while significantly reducing false positives. Therefore, it was selected as the final fraud detection model.

---

## Project Structure

```
Credit-Card-Fraud-Detection/
│
├── creditcard.csv
├── fraud_detection.ipynb
├── fraud_detection.py
├── README.md
├── requirements.txt
└── images/
```

---

## Future Improvements

- Hyperparameter tuning using GridSearchCV
- XGBoost implementation
- Model deployment using Flask or FastAPI
- Real-time fraud detection system
- Streamlit dashboard for visualization

---

## Conclusion

This project demonstrates the application of machine learning in detecting fraudulent credit card transactions. By applying SMOTE to address class imbalance and comparing multiple classification algorithms, Random Forest was identified as the most effective model for fraud detection.

---

## References

1. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique.
2. Pedregosa, F., et al. (2011). Scikit-Learn: Machine Learning in Python.
3. Credit Card Fraud Detection Dataset, Kaggle.
4. Imbalanced-Learn Documentation.

---

## Author

**Avinab K.C.**

Bachelor of Computer Science  
IIMS College, Kathmandu, Nepal

GitHub: https://github.com/your-username