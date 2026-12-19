"""
TraceMind Model Training & Evaluation Pipeline
Trains TF-IDF Vectorizer and Logistic Regression classifier on software failures,
compares against Linear Support Vector Classifier (LinearSVC),
evaluates on held-out test split, and exports artifacts.
"""

import os
import sys
import datetime

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Set matplotlib cache directory to /tmp before importing matplotlib
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

from src.data_preprocessing import get_train_test_data, check_data_leakage
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODELS_DIR, "classifier.pkl")
EVALUATION_REPORT_PATH = os.path.join(REPORTS_DIR, "evaluation.txt")
CONFUSION_MATRIX_PATH = os.path.join(REPORTS_DIR, "confusion_matrix.png")

def train_and_evaluate():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    print("=" * 70)
    print("TraceMind ML Training & Evaluation Pipeline")
    print("=" * 70)
    
    # 1. Load Stratified Train and Test Splits
    X_train, X_test, y_train, y_test, full_df = get_train_test_data(random_state=42)
    print(f"[*] Training Samples: {len(X_train)} | Testing Samples: {len(X_test)}")
    print(f"[*] Total Classes: {len(np.unique(y_train))}")
    
    # 2. Check for Near-Duplicate Leakage between Train and Test sets
    leakage = check_data_leakage(X_train, X_test, threshold=0.88)
    print(f"[*] Data Leakage Verification: Max Pairwise Similarity = {leakage['max_pairwise_similarity'] * 100:.2f}% (Leakage Detected: {leakage['leakage_detected']})")
    assert not leakage["leakage_detected"], f"Data leakage detected! High similarity pairs found: {leakage['high_similarity_count']}"

    # 3. Fit TF-IDF Feature Extractor strictly on Training Data
    print("[*] Fitting TfidfVectorizer on training set...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        token_pattern=r"(?u)\b\w+\b|[-+*/%=<>!]+"
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"[*] Vocabulary size: {len(vectorizer.vocabulary_)} n-grams")
    
    # 3. Model Training - Primary Classifier: Logistic Regression
    print("[*] Training Logistic Regression (Primary Classifier)...")
    lr_model = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    lr_model.fit(X_train_tfidf, y_train)
    y_pred_lr = lr_model.predict(X_test_tfidf)
    
    # Calculate Primary Evaluation Metrics
    acc_lr = accuracy_score(y_test, y_pred_lr)
    prec_macro_lr = precision_score(y_test, y_pred_lr, average="macro", zero_division=0)
    rec_macro_lr = recall_score(y_test, y_pred_lr, average="macro", zero_division=0)
    f1_macro_lr = f1_score(y_test, y_pred_lr, average="macro", zero_division=0)
    f1_weighted_lr = f1_score(y_test, y_pred_lr, average="weighted", zero_division=0)
    
    print("\n--- Logistic Regression Test Set Results ---")
    print(f"Accuracy:         {acc_lr * 100:.2f}%")
    print(f"Macro Precision:  {prec_macro_lr * 100:.2f}%")
    print(f"Macro Recall:     {rec_macro_lr * 100:.2f}%")
    print(f"Macro F1-Score:   {f1_macro_lr * 100:.2f}%")
    print(f"Weighted F1:      {f1_weighted_lr * 100:.2f}%")
    
    # 4. Model Training - Benchmark Classifier: Linear SVM
    print("\n[*] Training Linear Support Vector Classifier (LinearSVC) Benchmark...")
    svm_model = LinearSVC(C=1.0, random_state=42, max_iter=2000)
    svm_model.fit(X_train_tfidf, y_train)
    y_pred_svm = svm_model.predict(X_test_tfidf)
    
    acc_svm = accuracy_score(y_test, y_pred_svm)
    f1_svm = f1_score(y_test, y_pred_svm, average="macro", zero_division=0)
    print(f"LinearSVC Accuracy: {acc_svm * 100:.2f}% | Macro F1: {f1_svm * 100:.2f}%")
    
    # 5. Full Classification Report for Logistic Regression
    labels = sorted(list(np.unique(y_test)))
    report_text = classification_report(y_test, y_pred_lr, labels=labels, digits=4, zero_division=0)
    print("\nClassification Report (Held-out Test Set):")
    print(report_text)
    
    # 6. Confusion Matrix Generation
    cm = confusion_matrix(y_test, y_pred_lr, labels=labels)
    
    # Plot Confusion Matrix Heatmap
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="darkgrid")
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        square=True
    )
    plt.title("TraceMind: Confusion Matrix (Held-out Test Evaluation)", fontsize=13, pad=15)
    plt.xlabel("Predicted Failure Category", fontsize=11, labelpad=10)
    plt.ylabel("Ground Truth Category", fontsize=11, labelpad=10)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()
    print(f"[*] Confusion matrix plot saved to {CONFUSION_MATRIX_PATH}")
    
    # 7. Write Comprehensive Evaluation Report
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(EVALUATION_REPORT_PATH, "w") as f:
        f.write("=" * 72 + "\n")
        f.write("TRACEMIND: SOFTWARE FAILURE DIAGNOSIS EVALUATION REPORT\n")
        f.write("=" * 72 + "\n")
        f.write(f"Generated At: {now_str}\n")
        f.write(f"Total Dataset Size: {len(full_df)} samples\n")
        f.write(f"Training Split: {len(X_train)} samples (80.0%)\n")
        f.write(f"Testing Split:  {len(X_test)} samples (20.0%, Stratified)\n")
        f.write(f"Number of Failure Classes: {len(labels)}\n")
        f.write(f"Train/Test Data Leakage Check: PASSED (Max Pairwise Cosine Similarity: {leakage['max_pairwise_similarity'] * 100:.2f}%)\n\n")
        
        f.write("MODEL COMPARISON:\n")
        f.write("-" * 72 + "\n")
        f.write(f"1. Logistic Regression (Primary):\n")
        f.write(f"   - Accuracy:        {acc_lr * 100:.2f}%\n")
        f.write(f"   - Macro Precision: {prec_macro_lr * 100:.2f}%\n")
        f.write(f"   - Macro Recall:    {rec_macro_lr * 100:.2f}%\n")
        f.write(f"   - Macro F1-Score:  {f1_macro_lr * 100:.2f}%\n")
        f.write(f"   - Weighted F1:     {f1_weighted_lr * 100:.2f}%\n\n")
        
        f.write(f"2. Linear Support Vector Machine (LinearSVC Benchmark):\n")
        f.write(f"   - Accuracy:        {acc_svm * 100:.2f}%\n")
        f.write(f"   - Macro F1-Score:  {f1_svm * 100:.2f}%\n\n")
        
        f.write("DETAILED CLASSIFICATION REPORT (Logistic Regression):\n")
        f.write("-" * 72 + "\n")
        f.write(report_text + "\n\n")
        
        f.write("CONFUSION MATRIX:\n")
        f.write("-" * 72 + "\n")
        f.write("Classes Order:\n" + "\n".join([f"  {i}: {lbl}" for i, lbl in enumerate(labels)]) + "\n\n")
        f.write(np.array2string(cm) + "\n")
        f.write("=" * 72 + "\n")
        
    print(f"[*] Evaluation report saved to {EVALUATION_REPORT_PATH}")
    
    # 8. Persist Artifacts using Joblib
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(lr_model, CLASSIFIER_PATH)
    print(f"[*] Saved vectorizer to {VECTORIZER_PATH}")
    print(f"[*] Saved classifier to {CLASSIFIER_PATH}")
    
    return {
        "accuracy": acc_lr,
        "precision_macro": prec_macro_lr,
        "recall_macro": rec_macro_lr,
        "f1_macro": f1_macro_lr,
        "f1_weighted": f1_weighted_lr,
        "labels": labels,
        "confusion_matrix": cm.tolist()
    }

if __name__ == "__main__":
    train_and_evaluate()
