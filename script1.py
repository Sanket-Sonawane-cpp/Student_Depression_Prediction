from openai import models
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score
from xgboost import XGBClassifier
import seaborn as sns
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

# Load dataset
df = pd.read_csv("student_depression_dataset.csv")

# Basic inspection to understand structure and data types
print(df.shape)
print(df.info())

if "id" in df.columns:
    df = df.drop(columns=["id"])

# Drop low-variance / mostly zero columns that add noise
df = df.drop(columns=["Work Pressure", "Job Satisfaction"])
df = df.drop(columns=["Profession"])  # Drop original column after creating new feature to avoid multicollinearity

#Remove rows with invalid zero values in critical columns (CGPA, Work/Study_Hours, Study_Satisfaction)
df = df[(df["CGPA"] != 0) & (df["Work/Study Hours"] != 0)]

#remove rows with "Others" in Dietary Habits and Sleep Duration to focus on main categories
df = df[df["Dietary Habits"] != "Others"]
df = df[df["Sleep Duration"] != "Others"]

df = df[df["Academic Pressure"] != 0]

# Remove invalid Financial Stress entries (the "?" values)
df = df[df["Financial Stress"] != "?"]
df["Financial Stress"] = pd.to_numeric(df["Financial Stress"])

num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object', 'string']).columns

# Fill missing values in numerical columns using median (robust to outliers)
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing values in categorical columns using mode (most frequent value)
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])



#==================================== Tryng to create new features based on insights from EDA ====================================

# df["High_Academic_Pressure"] = (df["Academic Pressure"] >= 4).astype(int) --- IGNORE DOEST WORK---

# df = df.drop(columns=["CGPA"])  # Drop original column after creating new feature to avoid multicollinearity

for name, count in df["City"].value_counts().items():
    if  count <= 10:
        df.drop(df[df["City"] == name].index, inplace=True)
print(df["City"].value_counts())

#=================================================================================================================================



# Clean column names: remove spaces and special characters for easier handling
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "_")
df.columns = df.columns.str.replace("[^a-zA-Z0-9_]", "", regex=True)

# Convert binary categorical columns (Yes/No) into numeric (1/0)
for col in df.columns:
    if df[col].dtype == "object" and df[col].nunique() == 2:
        df[col] = df[col].map({"Yes": 1, "No": 0})

# Replace invalid zero values with median instead of dropping rows
# df["CGPA"] = df["CGPA"].replace(0, df["CGPA"].median())
# df["WorkStudy_Hours"] = df["WorkStudy_Hours"].replace(0, df["WorkStudy_Hours"].median())
# df["Study_Satisfaction"] = df["Study_Satisfaction"].replace(0, df["Study_Satisfaction"].median())

# Convert remaining categorical variables into numerical using one-hot encoding
df = pd.get_dummies(df, drop_first=True)

# Identify numerical columns again after encoding
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
num_cols = num_cols.drop("Depression")

# Handle outliers using IQR method (clip extreme values)
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[col] = np.clip(df[col], lower, upper)

# Separate features (X) and target variable (y)

y = df["Depression"]
X = df.drop("Depression", axis=1)

# Split dataset into training and testing sets (to evaluate model performance)
# Step 1: Split off test set first — put it away and don't touch it
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# Step 2: Split remaining into train + validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp
)

print(f"Train:      {X_train.shape[0]} rows")   # ~70%
print(f"Validation: {X_val.shape[0]} rows")     # ~15%
print(f"Test:       {X_test.shape[0]} rows")    # ~15%

# Initialize scaler for feature normalization
scaler = StandardScaler()

# Scale only numerical features (fit on training, transform both)
num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])
X_val[num_cols] = scaler.transform(X_val[num_cols])

# Final checks before model training
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)
print("Remaining nulls:", df.isnull().sum().sum())

model = XGBClassifier(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# Get feature importance from trained model
feature_importance = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

# Select top features (use min to avoid requesting more than available)
n_features_to_select = 30  # Keep top 75% of features
top_features = feature_importance.head(n_features_to_select).index.tolist()

models = {
    "XGBoost":             XGBClassifier(n_estimators=240, learning_rate=0.03, max_depth=4,
                                          subsample=0.9, colsample_bytree=0.85,
                                          random_state=42, eval_metric="logloss"),
    "LightGBM":            LGBMClassifier(n_estimators=250, learning_rate=0.05, max_depth=5,
                                           random_state=42, verbose=-1),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1),
    "Logistic Regression": LogisticRegression(max_iter=1200, random_state=42),
}
# Step 2 — Use validation set to compare models & tune
Val_accuracy = float("inf")
for name, m in models.items():
    m.fit(X_train, y_train)
    val_pred = m.predict(X_val)       # ← evaluate on validation, NOT test
    print(f"{name}: Val F1 = {f1_score(y_val, val_pred):.4f}")
    print(f"{name}: Val Accuracy = {accuracy_score(y_val, val_pred):.4f}")
    if accuracy_score(y_val, val_pred) < Val_accuracy:
        Val_accuracy = accuracy_score(y_val, val_pred)
        best_model = m

# Step 3 — Pick best model, then evaluate on test ONCE at the very end
y_pred = best_model.predict(X_test)  # ← touch test only here
print("Final Accuracy:", accuracy_score(y_test, y_pred))
print("Final F1:",       f1_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
# Analyze feature importance to understand key factors
'''feature_importance = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)'''
y_prob = best_model.predict_proba(X_test)[:, 1]

# Try different thresholds and see which balances precision/recall
for threshold in [0.4, 0.45, 0.5, 0.55, 0.6]:
    y_pred_thresh = (y_prob >= threshold).astype(int)
    print(f"Threshold {threshold}:")
    print(f"  Not Depressed Recall: {recall_score(y_test, y_pred_thresh, pos_label=0):.3f}")
    print(f"  Depressed Recall:     {recall_score(y_test, y_pred_thresh, pos_label=1):.3f}")
    print(f"  F1:                   {f1_score(y_test, y_pred_thresh):.3f}")
    print()
# print("\nTop 10 Important Features:\n", feature_importance.head(10))