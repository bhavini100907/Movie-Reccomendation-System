import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix,accuracy_score
from xgboost import XGBClassifier
import pickle


# Read the dataset file
df = pd.read_csv(r"C:\Users\HP\OneDrive\IWT\Desktop\INTERSHIP PROGRAM\creditcard (1).csv")

print(df.shape)
print(df.head())

# Checking if the data is imbalanced
print(df['Class'].value_counts())
print(df['Class'].value_counts(normalize=True)*100)


X = df.drop('Class', axis=1)
y = df['Class']

# Spliting the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# class weight computation
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(scale_pos_weight)

# Building the XGBoost model
xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    random_state=42
)

# training the model
xgb_model.fit(X_train, y_train)


# making the predictions on the dataset
y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)[:,1]


# Evaluate the model Performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

#Save the trained model
with open("fraud_model.pkl", "wb") as file:
    pickle.dump(xgb_model, file)
