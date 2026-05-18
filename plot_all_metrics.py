import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

TIMESTEPS = 5
FEATURES_PER_STEP = 13
TOTAL_FEATURES = 65

def reshape_for_lstm(X):
    n_samples = X.shape[0]
    n_features = X.shape[1]
    if n_features < TOTAL_FEATURES:
        padding = np.zeros((n_samples, TOTAL_FEATURES - n_features))
        X = np.hstack([X, padding])
    elif n_features > TOTAL_FEATURES:
        X = X[:, :TOTAL_FEATURES]
    return X.reshape(n_samples, TIMESTEPS, FEATURES_PER_STEP)

def main():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    print("Loading data...")
    df = pd.read_csv("real_training_data.csv")
    
    X = df.drop(columns=['is_intrusion'])
    y = df['is_intrusion']
    
    # We will use the same test split to ensure fairness
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    
    print("Evaluating Random Forest...")
    rf_model = joblib.load("rf_model.pkl")
    scaler_ml = joblib.load("scaler_ml.pkl")
    # For ML models, we need to apply the exact same feature dropping as during training
    # train_ml.py drops certain columns due to leakage/constants. We have to do the same.
    # To be perfectly fair, let's just re-calculate the drops on the full dataset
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
        except: continue
    drops = set(leak_candidates + const_cols)
    for col, cval in near_perfect:
        if col not in drops: drops.add(col)
        
    X_test_ml = X_test.drop(columns=list(drops), errors='ignore')
    X_test_ml_scaled = scaler_ml.transform(X_test_ml)
    
    rf_pred = rf_model.predict(X_test_ml_scaled)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_rec = recall_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred)
    
    print("Evaluating SVM...")
    svm_model = joblib.load("svm_model.pkl")
    svm_pred = svm_model.predict(X_test_ml_scaled)
    svm_acc = accuracy_score(y_test, svm_pred)
    svm_rec = recall_score(y_test, svm_pred)
    svm_f1 = f1_score(y_test, svm_pred)
    
    print("Evaluating LSTM...")
    scaler = joblib.load("scaler.pkl")
    X_test_scaled = scaler.transform(X_test)
    X_test_3d = reshape_for_lstm(X_test_scaled)
    
    from train import build_lstm_model
    model = build_lstm_model()
    model.load_weights("lstm_nids_model.h5")
    lstm_pred_prob = model.predict(X_test_3d, verbose=0)
    lstm_pred = (lstm_pred_prob > 0.5).astype(int).flatten()
    
    lstm_acc = accuracy_score(y_test, lstm_pred)
    lstm_rec = recall_score(y_test, lstm_pred)
    lstm_f1 = f1_score(y_test, lstm_pred)
    
    metrics = {
        'Random Forest': [rf_acc, rf_rec, rf_f1],
        'Linear SVM': [svm_acc, svm_rec, svm_f1],
        'LSTM': [lstm_acc, lstm_rec, lstm_f1]
    }
    
    # Plotting
    print("Plotting results...")
    sns.set_theme(style="whitegrid")
    
    labels = ['Accuracy', 'Recall', 'F1-Score']
    x = np.arange(len(labels))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    rects1 = ax.bar(x - width, metrics['Random Forest'], width, label='Random Forest', color='#2ca02c')
    rects2 = ax.bar(x, metrics['Linear SVM'], width, label='Linear SVM', color='#ff7f0e')
    rects3 = ax.bar(x + width, metrics['LSTM'], width, label='LSTM', color='#1f77b4')
    
    ax.set_ylabel('Scores', fontsize=12, fontweight='bold')
    ax.set_title('Model Comparison: Accuracy, Recall, and F1-Score', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_ylim(0.9, 1.05) # Because NIDS models are typically very high accuracy
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
            
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    
    plt.tight_layout()
    output_path = r"C:\Users\DELL\.gemini\antigravity\brain\593883b7-49d2-4af1-985b-bb2a7b384436\all_models_comparison.png"
    plt.savefig(output_path, dpi=300)
    print(f"Saved comparison graph to {output_path}")

if __name__ == '__main__':
    main()
