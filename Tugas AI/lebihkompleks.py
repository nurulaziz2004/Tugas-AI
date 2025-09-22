import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)

# =============================
# 1. Load Dataset
# =============================
file_path = "D:\Semester 7\AI\dataset_motor_realtime.csv"   # dataset hasil simulasi realtime
data = pd.read_csv(file_path)

FEATURES = ["tegangan", "arus", "suhu"]
TARGET = "label"

X = data[FEATURES]
y = data[TARGET]

# =============================
# 2. Exploratory Data Analysis (EDA)
# =============================
os.makedirs("output_dt_motor", exist_ok=True)

# Distribusi label
plt.figure(figsize=(5,4))
sns.countplot(x=y, palette="Set2")
plt.title("Distribusi Label (0=Sehat, 1=Bermasalah)")
plt.xlabel("Label")
plt.ylabel("Jumlah Data")
plt.tight_layout()
plt.savefig("output_dt_motor/distribusi_label.png")
plt.close()

# Distribusi dan boxplot tiap fitur
for col in FEATURES:
    plt.figure(figsize=(6,4))
    sns.histplot(data, x=col, hue="label", bins=30, kde=True, palette="Set1")
    plt.title(f"Distribusi {col} berdasarkan Label")
    plt.tight_layout()
    plt.savefig(f"output_dt_motor/distribusi_{col}.png")
    plt.close()

    plt.figure(figsize=(6,4))
    sns.boxplot(x=y, y=data[col], palette="Set3")
    plt.title(f"Boxplot {col} terhadap Label")
    plt.xlabel("Label")
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(f"output_dt_motor/boxplot_{col}.png")
    plt.close()

# Heatmap korelasi
plt.figure(figsize=(7,6))
sns.heatmap(data[FEATURES+[TARGET]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Heatmap Korelasi Antar Variabel")
plt.tight_layout()
plt.savefig("output_dt_motor/heatmap_korelasi.png")
plt.close()

# =============================
# 3. Split Data
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# =============================
# 4. Training Decision Tree
# =============================
print("\n==============================")
print("Training Decision Tree (criterion = gini)")
print("==============================")

model = DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=42)
model.fit(X_train, y_train)

# =============================
# 5. Evaluasi Model
# =============================
y_pred = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
print(f"Akurasi: {acc:.4f}")
report = classification_report(y_test, y_pred, target_names=["Sehat", "Bermasalah"])
print("\nClassification Report:")
print(report)

with open("output_dt_motor/classification_report.txt", "w") as f:
    f.write("Criterion = gini\n")
    f.write(f"Akurasi = {acc:.4f}\n\n")
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Sehat", "Bermasalah"],
            yticklabels=["Sehat", "Bermasalah"])
plt.title("Confusion Matrix (criterion = gini)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("output_dt_motor/confusion_matrix.png")
plt.close()

# =============================
# 6. Visualisasi Pohon
# =============================
plt.figure(figsize=(16,8))
plot_tree(model, feature_names=FEATURES, class_names=["Sehat", "Bermasalah"],
          filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree (criterion = gini)")
plt.tight_layout()
plt.savefig("output_dt_motor/tree.png")
plt.close()

rules_text = export_text(model, feature_names=FEATURES)
with open("output_dt_motor/tree_rules.txt", "w") as f:
    f.write(rules_text)

# =============================
# 7. Feature Importance
# =============================
importances = model.feature_importances_
feat_importance = pd.Series(importances, index=FEATURES).sort_values(ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x=feat_importance, y=feat_importance.index, palette="viridis")
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("output_dt_motor/feature_importance.png")
plt.close()

plt.figure(figsize=(6,6))
plt.pie(feat_importance, labels=feat_importance.index, autopct='%1.1f%%',
        startangle=90, colors=sns.color_palette("pastel"))
plt.title("Feature Importance Pie")
plt.tight_layout()
plt.savefig("output_dt_motor/feature_importance_pie.png")
plt.close()

# =============================
# 8. ROC Curve
# =============================
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1], color="navy", lw=2, linestyle="--")
plt.xlim([0.0,1.0])
plt.ylim([0.0,1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (criterion = gini)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("output_dt_motor/roc_curve.png")
plt.close()

# =============================
# 9. Precision-Recall Curve
# =============================
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
plt.figure(figsize=(6,5))
plt.plot(recall, precision, lw=2, color="green")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (criterion = gini)")
plt.tight_layout()
plt.savefig("output_dt_motor/pr_curve.png")
plt.close()

# =============================
# 10. Learning Curve
# =============================
plt.figure(figsize=(7,5))
train_sizes, train_scores, test_scores = learning_curve(
    DecisionTreeClassifier(max_depth=5, random_state=42),
    X, y, cv=5, train_sizes=np.linspace(0.1,1.0,10), n_jobs=-1
)
train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.plot(train_sizes, train_mean, "o-", color="blue", label="Training score")
plt.plot(train_sizes, test_mean, "o-", color="red", label="Cross-validation score")
plt.xlabel("Jumlah Data Latih")
plt.ylabel("Skor Akurasi")
plt.title("Learning Curve Decision Tree")
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("output_dt_motor/learning_curve.png")
plt.close()

print("\n✅ Semua hasil evaluasi & grafik tersimpan di folder 'output_dt_motor'")
