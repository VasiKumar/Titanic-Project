# =============================================================================
# 🚢 TITANIC SURVIVAL PREDICTION — RANDOM FOREST CLASSIFIER
# Dataset: Kaggle Titanic (https://www.kaggle.com/competitions/titanic)
# Fallback: Auto-downloaded from public GitHub mirror
# =============================================================================

# ── INSTALL (run once) ───────────────────────────────────────────────────────
# pip install pandas numpy scikit-learn matplotlib seaborn kaggle

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, RocCurveDisplay
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# Set INTERACTIVE_PLOTS=1 to open plot windows; default saves files only.
INTERACTIVE_PLOTS = os.environ.get("INTERACTIVE_PLOTS", "0") == "1"

# =============================================================================
# 1.  LOAD DATA
# =============================================================================
# ── Option A: Kaggle API ─────────────────────────────────────────────────────
# Place your kaggle.json (~/.kaggle/kaggle.json) then uncomment:
#   os.system("kaggle competitions download -c titanic --unzip -p ./data")
#   df = pd.read_csv("./data/train.csv")

# ── Option B: Auto-download from public mirror (default) ────────────────────
RAW_URL = (
    "https://raw.githubusercontent.com/"
    "datasciencedojo/datasets/master/titanic.csv"
)

DATA_PATH = "titanic.csv"
if not os.path.exists(DATA_PATH):
    print("📥 Downloading Titanic dataset …")
    import urllib.request
    urllib.request.urlretrieve(RAW_URL, DATA_PATH)
    print(f"   Saved → {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Dataset loaded  |  shape: {df.shape}")
print(df.head())

# =============================================================================
# 2.  EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
print("\n── Missing values ──────────────────────────────")
print(df.isnull().sum())
print("\n── Class balance ───────────────────────────────")
print(df["Survived"].value_counts())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(data=df, x="Survived", hue="Sex",   ax=axes[0], palette="Set2")
axes[0].set_title("Survival by Sex")
sns.histplot(data=df, x="Age",  hue="Survived", kde=True, ax=axes[1], palette="Set1")
axes[1].set_title("Age Distribution by Survival")
sns.countplot(data=df, x="Pclass", hue="Survived", ax=axes[2], palette="Set3")
axes[2].set_title("Survival by Passenger Class")
plt.tight_layout()
plt.savefig("eda_plots.png", dpi=120)
if INTERACTIVE_PLOTS:
    plt.show()
else:
    plt.close(fig)
print("📊 EDA plot saved → eda_plots.png")

# =============================================================================
# 3.  FEATURE ENGINEERING
# =============================================================================
data = df.copy()

# Title extraction from Name
data["Title"] = data["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
data["Title"] = data["Title"].replace(
    ["Lady","Countess","Capt","Col","Don","Dr","Major","Rev","Sir","Jonkheer","Dona"], "Rare"
)
data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})

# Family size
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
data["IsAlone"]    = (data["FamilySize"] == 1).astype(int)

# Age → fill with median per Title group
data["Age"] = data.groupby("Title")["Age"].transform(
    lambda x: x.fillna(x.median())
)

# Fare → fill missing with median
data["Fare"].fillna(data["Fare"].median(), inplace=True)

# Age & Fare binning
data["AgeBand"]  = pd.cut(data["Age"],  bins=5, labels=False)
data["FareBand"] = pd.qcut(data["Fare"], q=4, labels=False, duplicates="drop")

# Cabin: known/unknown
data["HasCabin"] = data["Cabin"].notna().astype(int)

# Embarked → fill & encode
data["Embarked"].fillna(data["Embarked"].mode()[0], inplace=True)

# Label-encode categoricals
le = LabelEncoder()
for col in ["Sex", "Embarked", "Title"]:
    data[col] = le.fit_transform(data[col].astype(str))

# =============================================================================
# 4.  FEATURE SELECTION
# =============================================================================
FEATURES = [
    "Pclass", "Sex", "AgeBand", "FareBand",
    "Embarked", "Title", "FamilySize", "IsAlone", "HasCabin"
]
TARGET = "Survived"

X = data[FEATURES]
y = data[TARGET]

print(f"\n🔧 Features used : {FEATURES}")
print(f"   Samples        : {len(X)}")

# =============================================================================
# 5.  TRAIN / TEST SPLIT
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n📂 Train size: {len(X_train)}  |  Test size: {len(X_test)}")

# =============================================================================
# 6.  HYPERPARAMETER TUNING  (GridSearchCV)
# =============================================================================
param_grid = {
    "n_estimators":      [100, 200],
    "max_depth":         [4, 6, 8, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf":  [1, 2],
}

base_rf = RandomForestClassifier(random_state=42, n_jobs=-1)
grid_search = GridSearchCV(
    base_rf, param_grid, cv=5,
    scoring="accuracy", verbose=1, n_jobs=-1
)
print("\n🔍 Running GridSearchCV …")
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
print(f"\n✅ Best params : {best_params}")
print(f"   CV accuracy : {grid_search.best_score_:.4f}")

# =============================================================================
# 7.  FINAL MODEL TRAINING
# =============================================================================
rf = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# =============================================================================
# 8.  EVALUATION
# =============================================================================
y_pred  = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

acc     = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print("\n" + "="*50)
print("         MODEL EVALUATION RESULTS")
print("="*50)
print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  ROC-AUC   : {roc_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Died","Survived"]))

# 5-Fold Cross-Validation on full data
cv_scores = cross_val_score(rf, X, y, cv=5, scoring="accuracy")
print(f"5-Fold CV  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# =============================================================================
# 9.  PLOTS
# =============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ── Confusion Matrix ─────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Died","Survived"]).plot(ax=axes[0], colorbar=False)
axes[0].set_title("Confusion Matrix")

# ── ROC Curve ────────────────────────────────────────────────────────────────
RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
axes[1].set_title(f"ROC Curve  (AUC = {roc_auc:.3f})")

# ── Feature Importance ───────────────────────────────────────────────────────
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
importances.plot(kind="barh", ax=axes[2], color="steelblue")
axes[2].set_title("Feature Importances")
axes[2].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig("rf_results.png", dpi=120)
if INTERACTIVE_PLOTS:
    plt.show()
else:
    plt.close(fig)
print("📊 Result plots saved → rf_results.png")

# =============================================================================
# 10. PREDICT ON NEW PASSENGERS  (example)
# =============================================================================
new_passengers = pd.DataFrame({
    "Pclass":     [1,   3,   2],
    "Sex":        [1,   0,   1],   # 1=male, 0=female (after LabelEncoder)
    "AgeBand":    [1,   3,   2],
    "FareBand":   [3,   0,   2],
    "Embarked":   [0,   2,   1],
    "Title":      [3,   1,   3],   # Mr, Miss, Mr …
    "FamilySize": [1,   5,   2],
    "IsAlone":    [1,   0,   0],
    "HasCabin":   [1,   0,   0],
})

preds = rf.predict(new_passengers)
probas = rf.predict_proba(new_passengers)[:, 1]

print("\n── Predictions for 3 new passengers ──────────────")
for i, (p, prob) in enumerate(zip(preds, probas), 1):
    status = "✅ SURVIVED" if p == 1 else "❌ DIED"
    print(f"  Passenger {i}: {status}  (confidence: {prob:.2%})")

print("\n🎉 Done!")