import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
import seaborn as sns
import matplotlib.pyplot as plt

# Suppress divide-by-zero RuntimeWarnings from sklearn internals
# that can appear when a constant column slips through to a scaler
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

# ──────────────────────────────────────────────
# 1. LOAD & INSPECT
# ──────────────────────────────────────────────
df = pd.read_csv("student_depression_dataset.csv")
print(df.shape)
print(df.info())

# ──────────────────────────────────────────────
# 2. PREPROCESSING
# ──────────────────────────────────────────────
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object', 'string']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

if "id" in df.columns:
    df = df.drop(columns=["id"])

df = df.drop(columns=["Work Pressure", "Job Satisfaction"])

df = df[(df["CGPA"] != 0) & (df["Work/Study Hours"] != 0)]
df = df[df["Dietary Habits"] != "Others"]
df = df[df["Sleep Duration"] != "Others"]
df = df[df["Financial Stress"] != "?"]

df = df.drop(columns=["CGPA"])


for idx, row in df.iterrows():
    if row["Age"] > 50:
        if row["Degree"] == "PhD":
            continue
        df.drop(idx, inplace=True)
    
# for name, count in df["City"].value_counts().items():
#     if  count <= 10:
#         df.drop(df[df["City"] == name].index, inplace=True)
# print(df["City"].value_counts())

df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "_")
df.columns = df.columns.str.replace("[^a-zA-Z0-9_]", "", regex=True)

for col in df.columns:
    if df[col].dtype == "object" and df[col].nunique() == 2:
        df[col] = df[col].map({"Yes": 1, "No": 0})

df["WorkStudy_Hours"] = df["WorkStudy_Hours"].replace(0, df["WorkStudy_Hours"].median())
df["Study_Satisfaction"] = df["Study_Satisfaction"].replace(0, df["Study_Satisfaction"].median())

df = pd.get_dummies(df, drop_first=True)

num_cols = df.select_dtypes(include=['int64', 'float64']).columns
num_cols = num_cols.drop("Depression")

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = np.clip(df[col], Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

X = df.drop("Depression", axis=1)
y = df["Depression"]

# ──────────────────────────────────────────────
# 3. CHECK CLASS BALANCE
# ──────────────────────────────────────────────
print("\nClass distribution (before balancing):")
print(y.value_counts())
print(y.value_counts(normalize=True).mul(100).round(1).astype(str) + "%")

# ──────────────────────────────────────────────
# 4. TRAIN/TEST SPLIT  (stratified)
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # stratify preserves class ratio
)

# ──────────────────────────────────────────────
# 5. REMOVE ZERO/NEAR-ZERO VARIANCE COLUMNS, THEN SCALE
#
#    Root cause of the RuntimeWarning: some one-hot encoded dummy columns
#    end up constant (all 0s or all 1s) after row-filtering and IQR clipping.
#    StandardScaler divides by std, so std=0 → NaN → the warning cascade.
#
#    Fix: VarianceThreshold(threshold=0) drops any column whose variance
#    is exactly 0 on the training set, then we scale the survivors.
# ──────────────────────────────────────────────
vt = VarianceThreshold(threshold=0)          # threshold=0 removes only perfectly constant cols
X_train_arr = vt.fit_transform(X_train)      # fit on train only
X_test_arr  = vt.transform(X_test)

kept_cols = X_train.columns[vt.get_support()]
dropped   = X_train.columns[~vt.get_support()].tolist()
if dropped:
    print(f"\nVarianceThreshold dropped {len(dropped)} constant column(s): {dropped}")

X_train = pd.DataFrame(X_train_arr, columns=kept_cols, index=X_train.index)
X_test  = pd.DataFrame(X_test_arr,  columns=kept_cols, index=X_test.index)

# Scale numerical columns only (fit on train, apply to both)
num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
scaler   = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols]  = scaler.transform(X_test[num_cols])

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Remaining nulls:", df.isnull().sum().sum())

# ──────────────────────────────────────────────
# 6. FEATURE SELECTION (top 30 from first-pass XGBoost)
# ──────────────────────────────────────────────
_model = XGBClassifier(
    n_estimators=250, learning_rate=0.05, max_depth=5,
    subsample=0.9, colsample_bytree=0.9,
    random_state=42, eval_metric='logloss'
)
_model.fit(X_train, y_train)

feature_importance = pd.Series(
    _model.feature_importances_, index=X_train.columns
).sort_values(ascending=False)

n_features_to_select = min(30, len(feature_importance))
top_features = feature_importance.head(n_features_to_select).index.tolist()
print(f"\nSelected {len(top_features)} features (out of {len(feature_importance)} available)")

X_train = X_train[top_features]
X_test = X_test[top_features]

# ──────────────────────────────────────────────
# 7. COMPUTE CLASS IMBALANCE RATIO
#    Used by XGBoost (scale_pos_weight), LightGBM (is_unbalance),
#    RandomForest (class_weight), LogisticRegression (class_weight)
# ──────────────────────────────────────────────
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight_value = neg_count / pos_count
print(f"\nscale_pos_weight = {scale_pos_weight_value:.2f}  (neg={neg_count}, pos={pos_count})")

# ──────────────────────────────────────────────
# 8. RESAMPLE TRAINING DATA
#    SMOTE and SMOTETomek applied to training set ONLY — test set is never touched
# ──────────────────────────────────────────────
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

smotetomek = SMOTETomek(random_state=42)
X_train_st, y_train_st = smotetomek.fit_resample(X_train, y_train)

print(f"\nOriginal training size : {len(y_train)}")
print(f"After SMOTE            : {len(y_train_smote)}")
print(f"After SMOTETomek       : {len(y_train_st)}")

# ──────────────────────────────────────────────
# 9. MODEL DEFINITIONS
#    Three variants per model:
#      (a) No balancing  — baseline
#      (b) Class weights — no resampling, model penalises minority misclassification
#      (c) SMOTETomek    — resampled training data, no class weights (avoid double-counting)
# ──────────────────────────────────────────────
base_xgb  = dict(n_estimators=250, learning_rate=0.05, max_depth=5,
                 subsample=0.9, colsample_bytree=0.9, random_state=42, eval_metric="logloss")
base_lgbm = dict(n_estimators=250, learning_rate=0.05, max_depth=5, random_state=42, verbose=-1)
base_rf   = dict(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
base_lr   = dict(max_iter=1000, random_state=42)

experiments = {
    # ── XGBoost ──────────────────────────────────────────────────────────
    "XGBoost — Baseline": (
        XGBClassifier(**base_xgb),
        X_train, y_train),
    "XGBoost — Class Weights": (
        XGBClassifier(**base_xgb, scale_pos_weight=scale_pos_weight_value),
        X_train, y_train),
    "XGBoost — SMOTE": (
        XGBClassifier(**base_xgb),
        X_train_smote, y_train_smote),
    "XGBoost — SMOTETomek": (
        XGBClassifier(**base_xgb),
        X_train_st, y_train_st),

    # ── LightGBM ─────────────────────────────────────────────────────────
    "LightGBM — Baseline": (
        LGBMClassifier(**base_lgbm),
        X_train, y_train),
    "LightGBM — Class Weights": (
        LGBMClassifier(**base_lgbm, class_weight="balanced"),
        X_train, y_train),
    "LightGBM — SMOTE": (
        LGBMClassifier(**base_lgbm),
        X_train_smote, y_train_smote),
    "LightGBM — SMOTETomek": (
        LGBMClassifier(**base_lgbm),
        X_train_st, y_train_st),

    # ── Random Forest ────────────────────────────────────────────────────
    "Random Forest — Baseline": (
        RandomForestClassifier(**base_rf),
        X_train, y_train),
    "Random Forest — Class Weights": (
        RandomForestClassifier(**base_rf, class_weight="balanced"),
        X_train, y_train),
    "Random Forest — SMOTE": (
        RandomForestClassifier(**base_rf),
        X_train_smote, y_train_smote),
    "Random Forest — SMOTETomek": (
        RandomForestClassifier(**base_rf),
        X_train_st, y_train_st),

    # ── Logistic Regression ──────────────────────────────────────────────
    "Logistic Regression — Baseline": (
        LogisticRegression(**base_lr),
        X_train, y_train),
    "Logistic Regression — Class Weights": (
        LogisticRegression(**base_lr, class_weight="balanced"),
        X_train, y_train),
    "Logistic Regression — SMOTE": (
        LogisticRegression(**base_lr),
        X_train_smote, y_train_smote),
    "Logistic Regression — SMOTETomek": (
        LogisticRegression(**base_lr),
        X_train_st, y_train_st),
}

# ──────────────────────────────────────────────
# 10. TRAIN & EVALUATE ALL EXPERIMENTS
# ──────────────────────────────────────────────
records = []
for name, (model, X_tr, y_tr) in experiments.items():
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    records.append({
        "Experiment" : name,
        "Accuracy"   : round(accuracy_score(y_test, y_pred), 4),
        "F1 Score"   : round(f1_score(y_test, y_pred), 4),
        "ROC-AUC"    : round(roc_auc_score(y_test, y_prob), 4),
    })

results_df = pd.DataFrame(records).sort_values("ROC-AUC", ascending=False)
print("\n" + "="*70)
print("FULL RESULTS (sorted by ROC-AUC)")
print("="*70)
print(results_df.to_string(index=False))

# ──────────────────────────────────────────────
# 11. SUMMARY TABLE — best variant per model family
# ──────────────────────────────────────────────
results_df["Model"] = results_df["Experiment"].str.split(" — ").str[0]
best_per_model = (
    results_df.sort_values("ROC-AUC", ascending=False)
              .groupby("Model", sort=False)
              .first()
              .reset_index()[["Model", "Experiment", "Accuracy", "F1 Score", "ROC-AUC"]]
)
print("\n" + "="*70)
print("BEST VARIANT PER MODEL (by ROC-AUC)")
print("="*70)
print(best_per_model.to_string(index=False))

# ──────────────────────────────────────────────
# 12. BAR CHART — ROC-AUC comparison
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
colors = results_df["ROC-AUC"].apply(
    lambda v: "#2ecc71" if v == results_df["ROC-AUC"].max() else "#3498db"
)
ax.barh(results_df["Experiment"], results_df["ROC-AUC"], color=colors)
ax.axvline(results_df["ROC-AUC"].min() - 0.005, color="grey", linewidth=0.5)
ax.set_xlabel("ROC-AUC")
ax.set_title("Model × Balancing Strategy — ROC-AUC Comparison\n(green = best)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("roc_auc_comparison.png", dpi=150)
plt.show()

# ──────────────────────────────────────────────
# 13. FEATURE IMPORTANCE — best overall model
# ──────────────────────────────────────────────
best_exp_name = results_df.iloc[0]["Experiment"]
print(f"\n★ Best overall: {best_exp_name}")

best_model_obj = experiments[best_exp_name][0]

if hasattr(best_model_obj, "feature_importances_"):
    fi = pd.Series(
        best_model_obj.feature_importances_,
        index=top_features
    ).sort_values(ascending=False)

    print(f"\nTop 10 Important Features ({best_exp_name}):\n", fi.head(10))

    fi.head(15).plot(kind='barh', figsize=(8, 6))
    plt.gca().invert_yaxis()
    plt.title(f"Feature Importance — {best_exp_name}")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()