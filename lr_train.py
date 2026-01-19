import pandas as pd
import numpy as np
import pickle

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


#Data Loading
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print("Train Data (First 5 rows):")
print(train_df.head())

print("\nTest Data (First 5 rows)")
print(test_df.head())


print("\nTrain Shape:", train_df.shape)
print("Test Shape:", test_df.shape)

#Check Missing Values
print("Missing values in train:\n", train_df.isnull().sum())
print("\nTotal missing values:", train_df.isnull().sum().sum())


#Check Duplicate Rows
print("Duplicate rows:", train_df.duplicated().sum())
train_df = train_df.drop_duplicates()


#Separate Features & Target
X = train_df.drop("price_range", axis=1)
y = train_df["price_range"]


if "id" in X.columns:
  X = X.drop("id", axis=1)



#Outlier Detection
numeric_cols = X.select_dtypes(include=np.number).columns

Q1 = X[numeric_cols].quantile(0.25)
Q3 = X[numeric_cols].quantile(0.75)
IQR = Q3 - Q1

outliers = ((X[numeric_cols] < (Q1 - 1.5*IQR)) | (X[numeric_cols] > (Q3 + 1.5*IQR))).sum()
print("Outliers:\n", outliers)


#Feature Engineering
X["pixel_area"] = X["px_height"] * X["px_width"]
X["screen_area"] = X["sc_h"] * X["sc_w"]

#Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    
    X, y, test_size=0.2, random_state=42, stratify=y
)


#Pipeline
pipeline_rf = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42))
])

pipeline_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=5000))
])

print("Random Forest Pipeline:\n", pipeline_rf)
print("\nLogistic Rgression Pipeline:\n", pipeline_lr)


#Cross-Validation and Primary Model Selection
cv_rf = cross_val_score(pipeline_rf, X_train, y_train, cv=5, scoring="accuracy")
cv_lr = cross_val_score(pipeline_lr, X_train, y_train, cv=5, scoring="accuracy")

print("Random Forest CV Scores:", cv_rf)
print("Random Forest Mean CV Accuracy:", cv_rf.std())

print("\nLogistic Regression CV Scores:", cv_lr)
print("Logistic Regression Mean CV Accuracy:", cv_lr.std())


if cv_rf.mean() >= cv_lr.mean():
  primary_pipeline = pipeline_rf
  primary_name = "Random Forest"

else:
  primary_pipeline = pipeline_lr
  primary_name = "Logistic Regression"

print("\nSelected Primary Model:", primary_name)


#Model Training
primary_pipeline.fit(X_train, y_train)


#Hyperparameter Tuning
param_grid_rf = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4]
}

param_grid_lr = {
    "model__C": [0.1, 1, 10, 50],
    "model__solver": ["lbfgs"]
}

gs_rf = GridSearchCV(
    pipeline_rf,
    param_grid=param_grid_rf,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

gs_lr = GridSearchCV(
    pipeline_lr,
    param_grid=param_grid_lr,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

gs_rf.fit(X_train, y_train)
gs_lr.fit(X_train, y_train)

print("Best RF Params:", gs_rf.best_params_)
print("Best RF CV Scores:", gs_rf.best_score_)

print("Best LR Params:", gs_lr.best_params_)
print("Best LR CV Scores:", gs_lr.best_score_)


#Best Model Selection
if gs_rf.best_score_ >= gs_lr.best_score_:
  best_model = gs_rf.best_estimator_
  best_model_name = "Random Forest"
  best_cv_score = gs_rf.best_score_

else:
  best_model = gs_lr.best_estimator_
  best_model_name = "Logistic Regression"
  best_cv_score = gs_lr.best_score_

print("Best Model:", best_model_name)
print("Best CV Accuracy:", best_cv_score)

y_pred = best_model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n",confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

X_final_test = test_df.copy()

test_ids = None
if "id" in X_final_test.columns:
  test_ids = X_final_test["id"]
  X_final_test = X_final_test.drop("id", axis=1)

X_final_test["pixel_area"] = X_final_test["px_height"] * X_final_test["px_width"]
X_final_test["screen_area"] = X_final_test["sc_h"] * X_final_test["sc_w"]

test_predictions = best_model.predict(X_final_test)

print("Test Prediction (first 10)", test_predictions[:10])


with open("best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("✅ Model saved as best_model.pkl")