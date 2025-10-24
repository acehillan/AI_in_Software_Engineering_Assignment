import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# Task 3: Predictive Analytics for Resource Allocation (Simulated Notebook)
# Goal: Train a model to predict 'issue priority' based on dataset features.
#
# NOTE: The target variable (Malignant/Benign) is repurposed here to model a
# binary resource allocation decision:
#   0: Low Priority Issue (Benign)
#   1: High Priority Issue (Malignant)
# ==============================================================================

# --- 1. Dataset Loading and Initial Inspection ---
print("--- 1. DATA LOADING & INSPECTION ---")
# Load the dataset (simulating a complex set of bug/ticket metrics)
data = load_breast_cancer(as_frame=True)
df = data.frame
# Rename the target column for better alignment with 'Issue Priority' concept
df = df.rename(columns={'target': 'Issue_Priority'})

# Display the first few rows and check structure
print(f"Dataset Shape: {df.shape}")
print(df.head())
print("\nIssue Priority Labels (0: Low Priority/Benign, 1: High Priority/Malignant):\n", df['Issue_Priority'].value_counts())

# --- 2. Data Preprocessing (Clean, Label, Split) ---

# A. Clean & Handle Missing Values (Check for Nulls)
print("\n--- 2A. DATA CLEANING & NULL CHECK ---")
# The sklearn dataset is clean, but a robust pipeline should check for nulls.
print("Missing values per column:\n", df.isnull().sum().loc[lambda x: x > 0])
# If there were missing values, imputation (e.g., df.fillna(df.mean(), inplace=True)) would occur here.

# B. Label (Feature and Target Separation)
X = df.drop('Issue_Priority', axis=1) # Features (e.g., bug severity metrics, code complexity)
y = df['Issue_Priority']           # Target (High/Low Priority)

# C. Split Data (Training and Testing Sets)
# We use stratification to ensure the test set has the same proportion of priorities as the full dataset.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# D. Scaling Features (Good practice for normalization, though less critical for Random Forest)
print("\n--- 2D. FEATURE SCALING ---")
scaler = StandardScaler()
# Fit scaler only on training data to prevent data leakage
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled successfully.")

# --- 3. Model Training (Random Forest) ---
print("\n--- 3. MODEL TRAINING (Random Forest) ---")
# Random Forest is chosen for its robustness, ability to handle non-linear data, and
# low risk of overfitting compared to other models.
# 'class_weight=balanced' helps handle potential slight imbalances in the priority distribution.
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')

# Train the model
model.fit(X_train_scaled, y_train)
print("Random Forest Classifier training complete.")

# --- 4. Prediction and Evaluation ---
print("\n--- 4. PREDICTION AND EVALUATION ---")

# Make predictions on the test set
y_pred = model.predict(X_test_scaled)

# Calculate performance metrics
accuracy = accuracy_score(y_test, y_pred)
# F1-score is crucial for imbalanced classification as it balances Precision and Recall.
f1_macro = f1_score(y_test, y_pred, average='macro')

print("\n--- Performance Metrics (Required Deliverables) ---")
print(f"Model Accuracy: {accuracy:.4f}")
print(f"F1-Score (Macro): {f1_macro:.4f}")

# Detailed report for full context and interpretation
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Low Priority (0)', 'High Priority (1)']))
print("--- End of Predictive Analytics Script ---")
