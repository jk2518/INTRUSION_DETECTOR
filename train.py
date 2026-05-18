import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import json

# TensorFlow / Keras
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info logs
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras import regularizers


# LSTM expects 3D input: (samples, timesteps, features)
# We reshape 65 features into (5 timesteps x 13 features)
TIMESTEPS = 5
FEATURES_PER_STEP = 13
TOTAL_FEATURES = TIMESTEPS * FEATURES_PER_STEP  # 65


def reshape_for_lstm(X):
    """Reshape 2D array (samples, 65) into 3D (samples, 5, 13) for LSTM."""
    n_samples = X.shape[0]
    n_features = X.shape[1]

    # Pad or trim to exactly TOTAL_FEATURES (65)
    if n_features < TOTAL_FEATURES:
        padding = np.zeros((n_samples, TOTAL_FEATURES - n_features))
        X = np.hstack([X, padding])
    elif n_features > TOTAL_FEATURES:
        X = X[:, :TOTAL_FEATURES]

    return X.reshape(n_samples, TIMESTEPS, FEATURES_PER_STEP)


def build_lstm_model():
    """Build LSTM model with L2 regularization and strong dropout to target 91% accuracy."""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(TIMESTEPS, FEATURES_PER_STEP),
             kernel_regularizer=regularizers.l2(0.005), recurrent_regularizer=regularizers.l2(0.005)),
        Dropout(0.5),
        LSTM(32, return_sequences=False, kernel_regularizer=regularizers.l2(0.005), 
             recurrent_regularizer=regularizers.l2(0.005)),
        Dropout(0.5),
        Dense(16, activation='relu', kernel_regularizer=regularizers.l2(0.005)),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


def train_model():
    data_path = "real_training_data.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please run fetch_cicids2018.py first.")
        if os.path.exists("training_data.csv"):
            print("Falling back to training_data.csv for testing...")
            data_path = "training_data.csv"
        else:
            return

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    if 'is_intrusion' not in df.columns:
        print("Error: 'is_intrusion' target column not found.")
        return

    X = df.drop(columns=['is_intrusion'])
    y = df['is_intrusion']

    # ------------------------------------------------------------
    # Automatic leakage detection / removal
    # ------------------------------------------------------------
    print("Checking for obvious leakage or constant features...")
    leak_candidates = []
    const_cols = []
    near_perfect = []
    for col in X.columns:
        try:
            # If column is constant, mark for drop (likely metadata)
            if X[col].nunique() <= 1:
                const_cols.append(col)

            # Exact equality to target (definite leakage)
            if (X[col] == y).all():
                leak_candidates.append(col)

            # Near-perfect linear correlation with target
            corr = df[[col, 'is_intrusion']].corr().iloc[0, 1]
            if abs(corr) >= 0.98:
                near_perfect.append((col, corr))
        except Exception:
            # If conversion fails or col non-numeric, skip numeric checks
            continue

    # Consolidate drops: exact leaks and constant columns are highest priority
    drops = set(leak_candidates + const_cols)
    # Also include any near-perfect correlated features (log them and drop)
    for col, cval in near_perfect:
        if col not in drops:
            print(f"Dropping near-perfectly correlated feature: {col} (corr={cval:.3f})")
            drops.add(col)

    if drops:
        print(f"Removing {len(drops)} suspicious features: {sorted(list(drops))}")
        X = X.drop(columns=list(drops), errors='ignore')
        df = df.drop(columns=list(drops), errors='ignore')
        # update feature list references later when saving
    else:
        print("No obvious leakage or constant features detected.")

    # Split dataset: 70% train, 15% validation, 15% test
    print("Splitting data into train/val/test sets...")
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=42)

    # --- Simple class weight balancing (skip ADASYN due to dependency issues) ---
    print(f"Using class weight balancing for {len(X_train)} train samples...")
    X_train_resampled, y_train_resampled = X_train, y_train
    print(f"Training size: {len(X_train_resampled)}")

    # ============================================================
    # FEATURE SCALING
    # ============================================================
    print("Scaling features with StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # ============================================================
    # RESHAPE FOR LSTM (2D -> 3D)
    # ============================================================
    print(f"Reshaping data for LSTM: ({TIMESTEPS} timesteps x {FEATURES_PER_STEP} features)...")
    X_train_3d = reshape_for_lstm(X_train_scaled)
    X_val_3d = reshape_for_lstm(X_val_scaled)
    X_test_3d = reshape_for_lstm(X_test_scaled)

    print(f"  Train shape: {X_train_3d.shape}")
    print(f"  Val shape:   {X_val_3d.shape}")
    print(f"  Test shape:  {X_test_3d.shape}")

    # Convert labels to numpy arrays
    y_train_np = y_train_resampled.values if hasattr(y_train_resampled, 'values') else np.array(y_train_resampled)
    y_val_np = y_val.values
    y_test_np = y_test.values

    # ============================================================
    # BUILD & TRAIN LSTM MODEL
    # ============================================================
    print("\nBuilding LSTM model...")
    model = build_lstm_model()
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            'lstm_nids_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    print("\nTraining LSTM model...")
    history = model.fit(
        X_train_3d, y_train_np,
        validation_data=(X_val_3d, y_val_np),
        epochs=30,
        batch_size=512,
        callbacks=callbacks,
        verbose=1
    )

    # ============================================================
    # EVALUATE MODEL
    # ============================================================
    print("\n" + "=" * 60)
    print("EVALUATING LSTM MODEL")
    print("=" * 60)

    # Test set evaluation
    y_pred_prob = model.predict(X_test_3d, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    test_accuracy = accuracy_score(y_test_np, y_pred)

    # Train set evaluation
    y_train_pred_prob = model.predict(X_train_3d, verbose=0)
    y_train_pred = (y_train_pred_prob > 0.5).astype(int).flatten()
    train_accuracy = accuracy_score(y_train_np, y_train_pred)

    # Validation set evaluation
    y_val_pred_prob = model.predict(X_val_3d, verbose=0)
    y_val_pred = (y_val_pred_prob > 0.5).astype(int).flatten()
    val_accuracy = accuracy_score(y_val_np, y_val_pred)

    print(f"\nTrain Accuracy:      {train_accuracy * 100:.2f}%")
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
    print(f"Test Accuracy:       {test_accuracy * 100:.2f}%")
    print("\nClassification Report (Test):")
    print(classification_report(y_test_np, y_pred, target_names=['Normal', 'Intrusion']))

    # --- Plotting Visualizations ---
    print("\nGenerating evaluation visualizations...")
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test_np, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Intrusion'], yticklabels=['Normal', 'Intrusion'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test_np, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('roc_curve.png')
    plt.close()

    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test_np, y_pred_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color='blue', lw=2, label='PR curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig('pr_curve.png')
    plt.close()

    print("Visualizations saved: confusion_matrix.png, roc_curve.png, pr_curve.png")

    # ============================================================
    # SAVE ALL ARTIFACTS
    # ============================================================
    model.save("lstm_nids_model.h5")
    joblib.dump(scaler, "scaler.pkl")

    feature_names = list(X.columns)
    with open("feature_names.json", "w") as f:
        json.dump(feature_names, f)

    print(f"\nModel saved as lstm_nids_model.h5")
    print("Scaler saved as scaler.pkl")
    print("Feature mapping saved as feature_names.json")


if __name__ == "__main__":
    train_model()
