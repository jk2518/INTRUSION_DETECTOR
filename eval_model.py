import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_curve, auc, precision_recall_curve, 
                             confusion_matrix, classification_report, f1_score, precision_score, recall_score)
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

def evaluate():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    print("Loading data...")
    df = pd.read_csv("real_training_data.csv")
    X = df.drop(columns=['is_intrusion'])
    y = df['is_intrusion']

    # Exact same split as train.py
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    
    print("Loading scaler and scaling data...")
    scaler = joblib.load("scaler.pkl")
    X_test_scaled = scaler.transform(X_test)
    X_test_3d = reshape_for_lstm(X_test_scaled)
    
    print("Loading model and predicting...")
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from train import build_lstm_model
    model = build_lstm_model()
    model.load_weights("lstm_nids_model.h5")
    y_pred_prob = model.predict(X_test_3d, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n================================")
    print(f"EXACT TEST ACCURACY: {acc*100:.4f}%")
    print(f"================================\n")
    
    print("Detailed Metrics (including Recall):")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Intrusion']))
    
    # Generate curves
    print("\nGenerating performance curves...")
    output_dir = "eda_plots"
    os.makedirs(output_dir, exist_ok=True)
    
    generate_roc_curve(y_test, y_pred_prob.flatten(), output_dir)
    generate_precision_recall_curve(y_test, y_pred_prob.flatten(), output_dir)
    generate_confusion_matrix(y_test, y_pred, output_dir)
    generate_metrics_comparison(y_test, y_pred, output_dir)
    generate_accuracy_vs_threshold(y_test, y_pred_prob.flatten(), output_dir)
    
    print(f"\nCurves saved to {output_dir}/ directory")

def generate_roc_curve(y_test, y_pred_prob, output_dir):
    """Generate ROC curve"""
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - LSTM Intrusion Detector', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC Curve saved (AUC: {roc_auc:.3f})")

def generate_precision_recall_curve(y_test, y_pred_prob, output_dir):
    """Generate Precision-Recall curve"""
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='green', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall (True Positive Rate)', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve - LSTM Intrusion Detector', fontsize=14, fontweight='bold')
    plt.legend(loc="best", fontsize=11)
    plt.grid(alpha=0.3)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'precision_recall_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Precision-Recall Curve saved (AUC: {pr_auc:.3f})")

def generate_confusion_matrix(y_test, y_pred, output_dir):
    """Generate Confusion Matrix heatmap"""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Normal', 'Intrusion'],
                yticklabels=['Normal', 'Intrusion'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.title('Confusion Matrix - LSTM Intrusion Detector', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion Matrix saved")

def generate_metrics_comparison(y_test, y_pred, output_dir):
    """Generate Metrics Comparison bar chart"""
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [accuracy, precision, recall, f1]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}\n({value*100:.2f}%)',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.ylabel('Score', fontsize=12, fontweight='bold')
    plt.title('Model Performance Metrics Comparison', fontsize=14, fontweight='bold')
    plt.ylim([0, 1.1])
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Metrics Comparison saved (Accuracy: {accuracy:.4f})")

def generate_accuracy_vs_threshold(y_test, y_pred_prob, output_dir):
    """Generate Accuracy across different classification thresholds"""
    thresholds = np.linspace(0, 1, 101)
    accuracies = []
    
    for threshold in thresholds:
        y_pred_threshold = (y_pred_prob >= threshold).astype(int)
        acc = accuracy_score(y_test, y_pred_threshold)
        accuracies.append(acc)
    
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, accuracies, linewidth=2.5, color='#1f77b4', label='Accuracy')
    plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Default Threshold (0.5)')
    plt.axhline(y=max(accuracies), color='green', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Max Accuracy ({max(accuracies):.4f})')
    
    # Mark the point at threshold 0.5
    idx_50 = int(50)
    plt.scatter([0.5], [accuracies[idx_50]], color='red', s=100, zorder=5)
    
    plt.xlabel('Classification Threshold', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
    plt.title('Accuracy vs Classification Threshold', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.xlim([0, 1])
    plt.ylim([min(accuracies)-0.01, 1.01])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'accuracy_vs_threshold.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Accuracy vs Threshold saved (Max: {max(accuracies):.4f})")

if __name__ == "__main__":
    evaluate()
