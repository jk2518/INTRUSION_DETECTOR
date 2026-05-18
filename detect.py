import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # must be BEFORE tensorflow

import pandas as pd
import numpy as np
import joblib
import json
import sys
import tensorflow as tf

# Must match train.py
TIMESTEPS = 5
FEATURES_PER_STEP = 13
TOTAL_FEATURES = TIMESTEPS * FEATURES_PER_STEP


def reshape_for_lstm(X):
    """Reshape 2D array into 3D (samples, 5, 13) for LSTM."""
    n_samples = X.shape[0]
    n_features = X.shape[1]

    if n_features < TOTAL_FEATURES:
        padding = np.zeros((n_samples, TOTAL_FEATURES - n_features))
        X = np.hstack([X, padding])
    elif n_features > TOTAL_FEATURES:
        X = X[:, :TOTAL_FEATURES]

    return X.reshape(n_samples, TIMESTEPS, FEATURES_PER_STEP)


def load_model_and_features(model_type='lstm'):
    features_path = "feature_names.json"
    
    if model_type == 'lstm':
        model_path = "lstm_nids_model.h5"
        scaler_path = "scaler.pkl"
    elif model_type == 'rf':
        model_path = "rf_model.pkl"
        scaler_path = "scaler_ml.pkl"
    elif model_type == 'svm':
        model_path = "svm_model.pkl"
        scaler_path = "scaler_ml.pkl"
    else:
        print(f"❌ Error: Unknown model type '{model_type}'")
        return None, None, None

    for path in [model_path, features_path, scaler_path]:
        if not os.path.exists(path):
            print(f"❌ Error: {path} not found. Run training script first.")
            return None, None, None

    if model_type == 'lstm':
        # Rebuild the model in code so we do not deserialize an old Keras config.
        from train import build_lstm_model
        model = build_lstm_model()
        model.load_weights(model_path)
    else:
        model = joblib.load(model_path)

    scaler = joblib.load(scaler_path)

    with open(features_path, "r") as f:
        expected_features = json.load(f)

    return model, expected_features, scaler


def detect(input_data_csv, model_type='lstm'):
    model, expected_features, scaler = load_model_and_features(model_type)
    if model is None:
        return

    print(f"\n📂 Loading data from: {input_data_csv}")

    try:
        df = pd.read_csv(input_data_csv)
    except Exception as e:
        print(f"❌ Error loading CSV: {e}")
        return

    # Save original
    df_original = df.copy()

    # ---------------- PREPROCESS ---------------- #
    df.columns = df.columns.astype(str).str.strip().str.lower()

    drop_cols = [
        'timestamp', 'flow id', 'src ip', 'dst ip',
        'src port', 'dst port', 'protocol', 'fwd seg size min'
    ]

    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    df_clean = df_clean.drop(columns=['label', 'is_intrusion'], errors='ignore')

    categorical_cols = df_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    if categorical_cols:
        df_clean = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)

    df_clean = df_clean.apply(pd.to_numeric, errors='coerce')
    df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_clean.fillna(0, inplace=True)

    # Align features
    missing_cols = set(expected_features) - set(df_clean.columns)
    for c in missing_cols:
        df_clean[c] = 0

    df_clean = df_clean[expected_features]

    # ---------------- MODEL ---------------- #
    X_scaled = scaler.transform(df_clean)

    print(f"🧠 Running {model_type.upper()} model...")

    if model_type == 'lstm':
        X_3d = reshape_for_lstm(X_scaled)
        probabilities = model.predict(X_3d, batch_size=1024, verbose=0).flatten()
        probabilities = np.clip(probabilities, 0.001, 0.999)
        threshold = 0.5
        predictions = (probabilities > threshold).astype(int)
    else:
        predictions = model.predict(X_scaled)
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(X_scaled)[:, 1]
        else:
            # LinearSVC does not have predict_proba
            decision_vals = model.decision_function(X_scaled)
            probabilities = 1 / (1 + np.exp(-decision_vals)) # Sigmoid to mock probability


    # ---------------- RESULTS ---------------- #
    results_df = df_original.copy()
    results_df['Prediction'] = ['INTRUSION' if p == 1 else 'NORMAL' for p in predictions]
    results_df['Probability'] = probabilities

    print(f"\n🔍 Showing first 10 results:\n")

    for i, row in results_df.head(10).iterrows():
        prob = row['Probability']
        pred = row['Prediction']

        confidence = prob if pred == 'INTRUSION' else (1 - prob)
        status = "🚨 INTRUSION" if pred == 'INTRUSION' else "✅ NORMAL"

        src = row.get('src ip', 'Unknown')
        dst = row.get('dst ip', 'Unknown')
        proto = row.get('protocol', 'Unknown')

        print(f"[{status}] {src} -> {dst} ({proto}) | "
              f"Prob: {prob:.4f} | Confidence: {confidence*100:.2f}%")

    total = len(results_df)
    intrusions = (results_df['Prediction'] == 'INTRUSION').sum()
    normal = total - intrusions

    print("\n📊 ===== FINAL SUMMARY =====")
    print(f"Total Connections : {total}")
    print(f"Intrusions        : {intrusions}")
    print(f"Normal            : {normal}")
    print(f"Intrusion Rate    : {(intrusions/total)*100:.2f}%")
    print("=================================")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Intrusion Detection")
    parser.add_argument("file_path", nargs="?", default="real_training_data.csv", help="Path to input CSV")
    parser.add_argument("--model", choices=["lstm", "rf", "svm"], default="lstm", help="Model to use (lstm, rf, svm)")
    args = parser.parse_args()

    print(f"📁 Using file: {args.file_path}")
    print(f"🤖 Selected Model: {args.model.upper()}")
    detect(args.file_path, args.model)