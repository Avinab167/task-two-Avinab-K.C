import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score

from imblearn.over_sampling import SMOTE

#loading the dataset
df = pd.read_csv("creditcard.csv")

print(df.head())
print(df.shape)

#basic EDA
print(df.info())
print(df.isnull().sum())
print(df['Class'].value_counts())

#defining features and target variable
X = df.drop('Class', axis=1)
y = df['Class']


#Scaling amount and time 
scaler = StandardScaler()

X[['Time', 'Amount']] = scaler.fit_transform(
    X[['Time', 'Amount']]
)


#Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


#applying SMOTE

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print(y_train.value_counts())
print(y_train_smote.value_counts())


#Logistic Regression
lr = LogisticRegression(max_iter=1000)

lr.fit(X_train_smote, y_train_smote)

y_pred_lr = lr.predict(X_test)

y_prob_lr = lr.predict_proba(X_test)[:,1]


#Evaluating logistic regression
print("LOGISTIC REGRESSION")

print(confusion_matrix(y_test, y_pred_lr))

print(classification_report(y_test, y_pred_lr))

print("ROC AUC:",
      roc_auc_score(y_test, y_prob_lr))


#Random Forest Classifier
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train_smote, y_train_smote)

y_pred_rf = rf.predict(X_test)

y_prob_rf = rf.predict_proba(X_test)[:,1]


#Evaluating Random Forest Classifier
print("RANDOM FOREST")

print(confusion_matrix(y_test, y_pred_rf))

print(classification_report(y_test, y_pred_rf))

print("ROC AUC:",
      roc_auc_score(y_test, y_prob_rf))


#Hyperparameter tuning for Random Forest Classifier
from sklearn.model_selection import GridSearchCV

params = {
    'n_estimators':[100,200],
    'max_depth':[5,10,None]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    params,
    cv=3,
    scoring='recall'
)

grid.fit(X_train_smote, y_train_smote)

print(grid.best_params_)