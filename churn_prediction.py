"""
CUSTOMER CHURN PREDICTION
=========================
Predicts customer churn for a subscription/banking service using
Logistic Regression, Random Forest, and Gradient Boosting.

Dataset: Churn_Modelling.xlsx (10,000 bank customers)
Target : Exited (1 = churned, 0 = retained)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
OUT = "/home/claude/"

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_excel("/mnt/user-data/uploads/Churn_Modelling.xlsx")
print("Dataset shape:", df.shape)
print(df["Exited"].value_counts(normalize=True) * 100)

# ---------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------

# --- 2a. Churn distribution ---
plt.figure(figsize=(6, 5))
ax = sns.countplot(data=df, x="Exited", hue="Exited", palette=["#2E86AB", "#E63946"], legend=False)
plt.title("Customer Churn Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Exited (0 = Retained, 1 = Churned)")
plt.ylabel("Number of Customers")
total = len(df)
for p in ax.patches:
    pct = f"{100 * p.get_height() / total:.1f}%"
    ax.annotate(f"{int(p.get_height())}\n({pct})", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT + "01_churn_distribution.png")
plt.close()

# --- 2b. Correlation heatmap (numeric features) ---
numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                 "HasCrCard", "IsActiveMember", "EstimatedSalary", "Exited"]
plt.figure(figsize=(9, 7))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5)
plt.title("Correlation Heatmap of Numeric Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT + "02_correlation_heatmap.png")
plt.close()

# --- 2c. Categorical features vs churn ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

geo_churn = df.groupby("Geography")["Exited"].mean() * 100
sns.barplot(x=geo_churn.index, y=geo_churn.values, hue=geo_churn.index, ax=axes[0],
            palette="viridis", legend=False)
axes[0].set_title("Churn Rate by Geography")
axes[0].set_ylabel("Churn Rate (%)")
for i, v in enumerate(geo_churn.values):
    axes[0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")

gender_churn = df.groupby("Gender")["Exited"].mean() * 100
sns.barplot(x=gender_churn.index, y=gender_churn.values, hue=gender_churn.index, ax=axes[1],
            palette="magma", legend=False)
axes[1].set_title("Churn Rate by Gender")
axes[1].set_ylabel("Churn Rate (%)")
for i, v in enumerate(gender_churn.values):
    axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")

active_churn = df.groupby("IsActiveMember")["Exited"].mean() * 100
sns.barplot(x=active_churn.index, y=active_churn.values, hue=active_churn.index, ax=axes[2],
            palette="crest", legend=False)
axes[2].set_title("Churn Rate by Active Membership")
axes[2].set_xlabel("Is Active Member (0 = No, 1 = Yes)")
axes[2].set_ylabel("Churn Rate (%)")
for i, v in enumerate(active_churn.values):
    axes[2].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")

plt.suptitle("Churn Rate Across Key Categorical Segments", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT + "03_categorical_churn_analysis.png")
plt.close()

# --- 2d. Numeric feature distributions vs churn ---
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
sns.histplot(data=df, x="Age", hue="Exited", kde=True, ax=axes[0, 0], palette=["#2E86AB", "#E63946"], multiple="stack")
axes[0, 0].set_title("Age Distribution by Churn Status")

sns.histplot(data=df, x="CreditScore", hue="Exited", kde=True, ax=axes[0, 1], palette=["#2E86AB", "#E63946"], multiple="stack")
axes[0, 1].set_title("Credit Score Distribution by Churn Status")

sns.boxplot(data=df, x="Exited", y="Balance", hue="Exited", ax=axes[1, 0], palette=["#2E86AB", "#E63946"], legend=False)
axes[1, 0].set_title("Account Balance by Churn Status")

sns.countplot(data=df, x="NumOfProducts", hue="Exited", ax=axes[1, 1], palette=["#2E86AB", "#E63946"])
axes[1, 1].set_title("Number of Products by Churn Status")

plt.tight_layout()
plt.savefig(OUT + "04_numeric_feature_analysis.png")
plt.close()

# ---------------------------------------------------------------
# 3. PREPROCESSING
# ---------------------------------------------------------------
model_df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
model_df = pd.get_dummies(model_df, columns=["Geography", "Gender"], drop_first=True)

X = model_df.drop(columns=["Exited"])
y = model_df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)

# ---------------------------------------------------------------
# 4. TRAIN MODELS
# ---------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced"),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=42),
}

results = {}
predictions = {}
probabilities = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

    predictions[name] = preds
    probabilities[name] = probs
    results[name] = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1 Score": f1_score(y_test, preds),
        "ROC-AUC": roc_auc_score(y_test, probs),
    }
    print(f"\n=== {name} ===")
    print(classification_report(y_test, preds, target_names=["Retained", "Churned"]))

results_df = pd.DataFrame(results).T
print("\nModel Comparison:\n", results_df)
results_df.to_csv(OUT + "model_comparison_metrics.csv")

# ---------------------------------------------------------------
# 5. CONFUSION MATRICES
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, preds) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"])
    ax.set_title(f"{name}\nAccuracy: {results[name]['Accuracy']:.3f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices — Model Comparison", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT + "05_confusion_matrices.png")
plt.close()

# ---------------------------------------------------------------
# 6. ROC CURVES
# ---------------------------------------------------------------
plt.figure(figsize=(7, 6))
colors = ["#2E86AB", "#E63946", "#2A9D8F"]
for (name, probs), color in zip(probabilities.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = results[name]["ROC-AUC"]
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, linewidth=2)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT + "06_roc_curves.png")
plt.close()

# ---------------------------------------------------------------
# 7. MODEL PERFORMANCE COMPARISON BAR CHART
# ---------------------------------------------------------------
plt.figure(figsize=(10, 6))
results_df_plot = results_df.reset_index().melt(id_vars="index", var_name="Metric", value_name="Score")
results_df_plot.rename(columns={"index": "Model"}, inplace=True)
sns.barplot(data=results_df_plot, x="Metric", y="Score", hue="Model", palette=colors)
plt.title("Model Performance Comparison", fontsize=14, fontweight="bold")
plt.ylim(0, 1)
plt.ylabel("Score")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT + "07_model_performance_comparison.png")
plt.close()

# ---------------------------------------------------------------
# 8. FEATURE IMPORTANCE (Random Forest & Gradient Boosting)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, name in zip(axes, ["Random Forest", "Gradient Boosting"]):
    importances = pd.Series(models[name].feature_importances_, index=X.columns).sort_values(ascending=True)
    importances.plot(kind="barh", ax=ax, color="#2A9D8F")
    ax.set_title(f"Feature Importance — {name}")
    ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(OUT + "08_feature_importance.png")
plt.close()

# Logistic Regression coefficients (magnitude = influence, direction matters)
plt.figure(figsize=(8, 6))
coef = pd.Series(models["Logistic Regression"].coef_[0], index=X.columns).sort_values()
colors_coef = ["#E63946" if v > 0 else "#2E86AB" for v in coef.values]
coef.plot(kind="barh", color=colors_coef)
plt.title("Logistic Regression Coefficients\n(red = increases churn risk, blue = decreases)", fontsize=13)
plt.xlabel("Coefficient Value")
plt.tight_layout()
plt.savefig(OUT + "09_logistic_regression_coefficients.png")
plt.close()

# ---------------------------------------------------------------
# 9. BEST MODEL SUMMARY
# ---------------------------------------------------------------
best_model_name = results_df["ROC-AUC"].idxmax()
print(f"\nBest performing model based on ROC-AUC: {best_model_name}")
print(results_df.loc[best_model_name])

print("\nAll images and metrics saved successfully.")
