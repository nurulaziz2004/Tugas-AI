import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score

# Folder kerja sekarang
current_folder = os.getcwd()

# 1. Load dataset motor
df = pd.read_csv(os.path.join(current_folder, "D:\Semester 7\AI\dataset_motor_realtime.csv"))

# 2. Tentukan fitur dan target
FEATURES = ["tegangan", "arus", "suhu"]
TARGET = "label"

X = df[FEATURES]
y = df[TARGET]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# 4. Training Decision Tree
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluasi model
y_pred = model.predict(X_test)
print("Akurasi:", accuracy_score(y_test, y_pred))

# === 📊 BAGIAN GRAFIK ===
os.makedirs(os.path.join(current_folder, "static"), exist_ok=True)

# a. Visualisasi pohon keputusan
plt.figure(figsize=(13, 7))
plot_tree(
    model,
    feature_names=FEATURES,
    class_names=["Sehat", "Bermasalah"],
    filled=True,
    rounded=True
)
plt.tight_layout()
plt.savefig(os.path.join(current_folder, "static/tree.png"), dpi=140)
plt.close()

# b. Histogram distribusi setiap fitur
for col in FEATURES:
    plt.figure(figsize=(7, 5))
    sns.histplot(df, x=col, hue="label", bins=30, kde=True, palette="Set1")
    plt.title(f"Distribusi {col} berdasarkan Status Motor")
    plt.savefig(os.path.join(current_folder, f"static/hist_{col}.png"), dpi=140)
    plt.close()

# c. Boxplot untuk mendeteksi outlier
plt.figure(figsize=(10, 6))
df_melt = df.melt(id_vars="label", value_vars=FEATURES, var_name="Fitur", value_name="Nilai")
sns.boxplot(x="Fitur", y="Nilai", hue="label", data=df_melt, palette="Set2")
plt.title("Boxplot Fitur berdasarkan Status Motor")
plt.savefig(os.path.join(current_folder, "static/boxplot.png"), dpi=140)
plt.close()

# d. Heatmap korelasi antar fitur
plt.figure(figsize=(7, 5))
sns.heatmap(df[FEATURES + [TARGET]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Korelasi antar Fitur dan Label")
plt.savefig(os.path.join(current_folder, "static/heatmap.png"), dpi=140)
plt.close()

# 6. Export aturan pohon ke teks
tree_rules_text = export_text(model, feature_names=FEATURES)
print(tree_rules_text)
