import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
import joblib

def train_ml_models():
    data_path = "real_training_data.csv"
    if not os.path.exists(data_path):
        if os.path.exists("training_data.csv"):
            data_path = "training_data.csv"
        else:
            print("Training data not found.")
            return

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    if 'is_intrusion' not in df.columns:
        print("Error: 'is_intrusion' target column not found.")
        return

    X = df.drop(columns=['is_intrusion'])
    y = df['is_intrusion']

    print("Checking for obvious leakage or constant features...")
    leak_candidates = []
    const_cols = []
    near_perfect = []
    for col in X.columns:
        try:
            if X[col].nunique() <= 1:
                const_cols.append(col)
            if (X[col] == y).all():
                leak_candidates.append(col)
            corr = df[[col, 'is_intrusion']].corr().iloc[0, 1]
            if abs(corr) >= 0.98:
                near_perfect.append((col, corr))
        except Exception:
            continue

    drops = set(leak_candidates + const_cols)
    for col, cval in near_perfect:
        if col not in drops:
            drops.add(col)

    if drops:
        print(f"Removing {len(drops)} suspicious features.")
        X = X.drop(columns=list(drops), errors='ignore')

    # Split dataset
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Scale features
    print("Scaling features with StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n" + "="*40)
    print("Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_scaled, y_train)
    
    rf_pred = rf_model.predict(X_test_scaled)
    print("Random Forest Test Accuracy:", accuracy_score(y_test, rf_pred))
    print("Classification Report:")
    print(classification_report(y_test, rf_pred))
    joblib.dump(rf_model, "rf_model.pkl")

    print("\n" + "="*40)
    print("Training Linear SVM Classifier...")
    # Using LinearSVC because standard SVC can be extremely slow on large datasets
    svm_model = LinearSVC(random_state=42, dual=False)
    svm_model.fit(X_train_scaled, y_train)

    svm_pred = svm_model.predict(X_test_scaled)
    print("SVM Test Accuracy:", accuracy_score(y_test, svm_pred))
    print("Classification Report:")
    print(classification_report(y_test, svm_pred))
    joblib.dump(svm_model, "svm_model.pkl")
    
    # Save the scaler for inference
    joblib.dump(scaler, "scaler_ml.pkl")
    print("\nModels and scaler saved successfully.")

if __name__ == "__main__":
    train_ml_models()
