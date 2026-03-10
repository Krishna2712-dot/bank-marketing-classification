# -*- coding: utf-8 -*-
"""
================================================================================
Project  : Bank Marketing - Term Deposit Subscription Prediction
Dataset  : UCI Bank Marketing Dataset (bank-full.csv)
Goal     : Predict whether a client will subscribe to a term deposit ('y')
           using supervised classification models.
Models   : Decision Tree, Gaussian Naive Bayes, K-Nearest Neighbors (KNN)
Author   : Krishna
================================================================================
"""

# =============================================================================
# 1. Importing Libraries
# =============================================================================
# Core data-handling and numerical libraries
import pandas as pd
import numpy as np

# Visualisation libraries for charts and heatmaps
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn utilities for splitting, scaling, and evaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

# Classifier algorithms used in this project
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# =============================================================================
# 2. Load the Dataset
# =============================================================================
# The dataset uses ',' as a delimiter (default)
df = pd.read_csv('bank-full.csv')
print("Dataset shape:", df.shape)
print(df.head())

# --- Exploratory overview ---
# Display column types and non-null counts to understand the data structure
print("\n--- Dataset Info ---")
df.info()

# Check how many missing / 'unknown' values exist per column before cleaning
print("\n--- Missing Value Count (before cleaning) ---")
print(df.isnull().sum())
print(f"\nTotal missing values: {df.isnull().sum().sum()}")

# =============================================================================
# 3. Preprocessing
# =============================================================================
# Replace the string 'unknown' with NaN so pandas can handle it uniformly
df.replace('unknown', np.nan, inplace=True)

# Show updated missing-value counts after converting 'unknown' to NaN
print("\n--- Missing Value Count (after converting 'unknown' to NaN) ---")
print(df.isnull().sum())
print(f"\nTotal missing values: {df.isnull().sum().sum()}")

# Drop rows with any missing value — a simple strategy to keep the data clean
df.dropna(inplace=True)
print(f"\nDataset shape after dropping missing rows: {df.shape}")

# --- Label Encoding ---
# Each categorical column needs its own LabelEncoder so the mapping stays
# consistent and one encoder does not overwrite another column's mapping.
categorical_cols = df.select_dtypes(include=['object']).columns
label_encoders = {}  # store encoders in case we need inverse transforms later

for col in categorical_cols:
    le = LabelEncoder()                    # fresh encoder for every column
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le               # save for potential future use

# Separate the feature matrix (X) from the target vector (y)
X = df.drop('y', axis=1)
y = df['y']

# Standardise features so that distance-based models like KNN are not biased
# by columns with larger numeric ranges
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 80-20 train-test split with a fixed seed for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =============================================================================
# 4. Train and Evaluate Models
# =============================================================================
# Define the three classifiers to compare
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = {}       # stores metric scores for the summary table
predictions = {}   # stores y_pred arrays so we don't retrain later

for name, model in models.items():
    # Fit the model on the training set
    model.fit(X_train, y_train)

    # Generate predictions on the held-out test set
    y_pred = model.predict(X_test)

    # Save predictions for reuse (e.g. confusion matrices below)
    predictions[name] = y_pred

    # Compute the four key classification metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = [acc, prec, rec, f1]

    # Print a detailed per-class report for quick inspection
    print(f"\n{name} Classification Report:")
    print(classification_report(y_test, y_pred))

# =============================================================================
# 5. Compare Results
# =============================================================================
# Build a tidy DataFrame from the results dict for easy comparison
results_df = pd.DataFrame(results,
                          index=['Accuracy', 'Precision', 'Recall', 'F1-Score'])
results_df = results_df.T.sort_values(by='Accuracy', ascending=False).round(3)

print("\n--- Model Performance Summary ---")
print(results_df)

# Identify the best performers by accuracy and F1-score
best_acc_model = results_df['Accuracy'].idxmax()
best_f1_model = results_df['F1-Score'].idxmax()

print(f"\n✅ The best model overall (Accuracy): {best_acc_model}")
print(f"⭐ Highest F1-Score achieved by: {best_f1_model}")

# --- Bar chart comparing all metrics across models ---
results_df.T.plot(kind='bar', figsize=(10, 6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# =============================================================================
# 6. Confusion Matrices (reusing stored predictions — no retraining needed)
# =============================================================================
for name in models:
    cm = confusion_matrix(y_test, predictions[name])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()