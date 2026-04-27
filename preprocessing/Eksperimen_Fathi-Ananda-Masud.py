# %% [markdown]
# # Eksperimen Machine Learning - Iris Dataset
# **Nama**: Fathi Ananda Mas'ud
# **Email**: fathiananda00@gmail.com
# **Dataset**: Iris Dataset
# **Framework**: Scikit-Learn
#
# Notebook ini mengikuti Template Eksperimen MSML dari Dicoding.

# %% [markdown]
# ## 1. Setup & Import Library

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings("ignore")

print("Library berhasil diimport!")

# %% [markdown]
# ## 2. Data Loading

# %%
# Load dataset Iris
iris = load_iris(as_frame=True)
df = iris.frame
df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]

# Simpan raw dataset
df.to_csv("iris_raw.csv", index=False)
print(f"Dataset shape: {df.shape}")
print(f"\nSample data:")
df.head()

# %%
print(f"Info dataset:")
df.info()

# %%
print(f"\nStatistik deskriptif:")
df.describe()

# %% [markdown]
# ## 3. Exploratory Data Analysis (EDA)

# %%
print("Missing values per kolom:")
print(df.isnull().sum())
print(f"\nTotal missing values: {df.isnull().sum().sum()}")

# %%
print("Distribusi target class:")
print(df["target"].value_counts())
print(f"\nClass names: {iris.target_names}")

# %%
# Visualisasi distribusi fitur
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

for ax, feat, color in zip(axes.flatten(), features, colors):
    df[feat].hist(ax=ax, color=color, edgecolor="white", bins=20)
    ax.set_title(f"Distribusi {feat}", fontsize=11)
    ax.set_xlabel(feat)
    ax.set_ylabel("Frekuensi")

plt.suptitle("Distribusi Fitur - Iris Dataset\nFathi Ananda Mas'ud", y=1.02)
plt.tight_layout()
plt.savefig("eda_distribution.png", bbox_inches="tight", dpi=100)
plt.show()
print("Plot disimpan: eda_distribution.png")

# %%
# Pairplot
target_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
df_vis = df.copy()
df_vis["species"] = df_vis["target"].map(target_map)

fig = plt.figure(figsize=(10, 8))
for i, feat1 in enumerate(features):
    for j, feat2 in enumerate(features):
        if i != j:
            ax = plt.subplot(4, 4, i * 4 + j + 1)
            for cls in [0, 1, 2]:
                mask = df_vis["target"] == cls
                ax.scatter(
                    df_vis.loc[mask, feat2],
                    df_vis.loc[mask, feat1],
                    label=target_map[cls], s=10, alpha=0.7
                )
            ax.set_xlabel(feat2[:5], fontsize=7)
            ax.set_ylabel(feat1[:5], fontsize=7)
            ax.tick_params(labelsize=6)

plt.suptitle("Scatter Matrix - Iris\nFathi Ananda Mas'ud", y=1.01)
plt.tight_layout()
plt.savefig("eda_scatter.png", bbox_inches="tight", dpi=100)
plt.show()

# %%
# Korelasi heatmap
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[features].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax)
ax.set_title("Korelasi Antar Fitur\nFathi Ananda Mas'ud")
plt.tight_layout()
plt.savefig("eda_correlation.png", bbox_inches="tight", dpi=100)
plt.show()

# %% [markdown]
# ## 4. Data Preprocessing

# %%
# 4.1 Handling Missing Values
print("Missing values sebelum preprocessing:")
print(df.isnull().sum())
df_clean = df.dropna()
print(f"\nShape setelah dropna: {df_clean.shape}")

# %%
# 4.2 Remove Duplicates
before = df_clean.shape[0]
df_clean = df_clean.drop_duplicates()
print(f"Duplikat dihapus: {before - df_clean.shape[0]} baris")
print(f"Shape setelah remove duplicates: {df_clean.shape}")

# %%
# 4.3 Feature Scaling (StandardScaler)
scaler = StandardScaler()
X = df_clean[features].copy()
y = df_clean["target"].copy()

X_scaled = pd.DataFrame(
    scaler.fit_transform(X),
    columns=features
)
print("Sebelum scaling (5 baris pertama):")
print(X.head())
print("\nSetelah scaling (5 baris pertama):")
print(X_scaled.head())

# %%
# 4.4 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape}")
print(f"Test size : {X_test.shape}")

# %%
# Simpan dataset preprocessed
df_preprocessed = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
df_preprocessed.to_csv("iris_preprocessing.csv", index=False)
print(f"\nDataset preprocessed disimpan: iris_preprocessing.csv")
print(f"Shape: {df_preprocessed.shape}")

# %% [markdown]
# ## 5. Modelling (Eksperimen Manual)

# %%
# Training Model
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)
print("Model berhasil dilatih!")

# %%
# Evaluasi
y_pred = model.predict(X_test)
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall    = recall_score(y_test, y_pred, average="weighted")
f1        = f1_score(y_test, y_pred, average="weighted")

print("=" * 40)
print("  HASIL EVALUASI MODEL")
print("=" * 40)
print(f"  Accuracy : {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall   : {recall:.4f}")
print(f"  F1-Score : {f1:.4f}")
print("=" * 40)

# %%
# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Setosa", "Versicolor", "Virginica"],
            yticklabels=["Setosa", "Versicolor", "Virginica"], ax=ax)
ax.set_title("Confusion Matrix\nFathi Ananda Mas'ud")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix_experiment.png", bbox_inches="tight", dpi=100)
plt.show()

# %%
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=["Setosa", "Versicolor", "Virginica"]))

# %% [markdown]
# ## 6. Kesimpulan
#
# - Dataset Iris berhasil dimuat, dieksplorasi, dan dipreprocessing.
# - Tidak ditemukan missing values maupun duplikat pada dataset.
# - Fitur diskala menggunakan StandardScaler.
# - Model RandomForestClassifier mencapai akurasi **96.67%** pada test set.
# - File `iris_preprocessing.csv` sudah siap untuk digunakan pada tahap modelling berikutnya.
