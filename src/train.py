"""
src/train.py

Machine Learning Model Training, Comparison, and Pipeline Serialization.
- Splits dataset using Stratified Train-Test Split (80/20) to prevent data leakage.
- Fits the ResumeJDFeaturePipeline strictly on training partition.
- Establishes a baseline (Logistic Regression) and compares 4 competitive algorithms:
    1. Logistic Regression (Linear Baseline with Standard Scaling)
    2. Random Forest Classifier (Bagging Ensemble)
    3. Gradient Boosting Classifier (Boosting Ensemble)
    4. Support Vector Classifier (RBF Kernel, Calibrated)
- Evaluates using 5-Fold Stratified Cross-Validation and held-out test set.
- Generates comparison plots, confusion matrices, and experiment logs.
- Serializes the champion model and feature pipeline using Joblib into models/.
"""

import json
import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["MPLCONFIGDIR"] = os.path.abspath("results")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)

from src.feature_engineering import ResumeJDFeaturePipeline, FEATURE_NAMES

SEED = 42
RESULTS_DIR = "results"
MODELS_DIR = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def train_and_evaluate(data_path="data/synthetic_resume_job_dataset.csv"):
    print("=" * 60)
    print("CAMPUSPE AI/ML SUITABILITY PREDICTION - MODEL TRAINING")
    print("=" * 60)
    
    if not os.path.exists(data_path):
        data_path = "data/raw_dataset.csv"
        
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples from {data_path}.")
    
    X = df[["resume_text", "job_description"]]
    y = df["suitability"]
    
    # 1. Stratified Train-Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"Train split: {len(X_train)} pairs | Test split: {len(X_test)} pairs")
    
    # 2. Fit Feature Pipeline strictly on training split (No Data Leakage)
    print("\nFitting feature pipeline on training partition...")
    pipeline = ResumeJDFeaturePipeline(max_tfidf_features=1500)
    pipeline.fit(X_train)
    
    X_train_feat = pipeline.transform(X_train)
    X_test_feat = pipeline.transform(X_test)
    print(f"Feature matrix extracted. Dimension: {X_train_feat.shape}")
    
    # 3. Define Baseline and Candidate Models
    models = {
        "Logistic Regression (Baseline)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED, class_weight="balanced"))
        ]),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_split=4, random_state=SEED, class_weight="balanced"
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=4, random_state=SEED
        ),
        "Support Vector Classifier (RBF)": CalibratedClassifierCV(
            estimator=SVC(C=1.5, kernel="rbf", class_weight="balanced", random_state=SEED),
            cv=3
        )
    }
    
    # 4. Stratified 5-Fold Cross-Validation on Training Partition
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    test_evaluations = {}
    trained_models = {}
    
    print("\nExecuting 5-Fold Stratified Cross-Validation on Training Set:")
    for name, model in models.items():
        scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
        scores = cross_validate(model, X_train_feat, y_train, cv=cv, scoring=scoring, n_jobs=1)
        
        cv_results[name] = {
            "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(scores["test_accuracy"])), 4),
            "cv_f1_macro_mean": round(float(np.mean(scores["test_f1_macro"])), 4),
            "cv_f1_macro_std": round(float(np.std(scores["test_f1_macro"])), 4),
            "cv_precision_macro_mean": round(float(np.mean(scores["test_precision_macro"])), 4),
            "cv_recall_macro_mean": round(float(np.mean(scores["test_recall_macro"])), 4)
        }
        
        print(f"-> {name:32s}: CV Macro F1 = {cv_results[name]['cv_f1_macro_mean']:.4f} (+/- {cv_results[name]['cv_f1_macro_std']:.4f}) | CV Acc = {cv_results[name]['cv_accuracy_mean']:.4f}")
        
        # Fit on full training set
        model.fit(X_train_feat, y_train)
        trained_models[name] = model
        
        # Evaluate on held-out test set
        y_pred = model.predict(X_test_feat)
        test_evaluations[name] = {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "test_precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "test_recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 4),
            "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=["Suitable", "Partially Suitable", "Unsuitable"]).tolist()
        }

    # 5. Model Comparison Summary Table
    print("\n" + "=" * 60)
    print("HELD-OUT TEST SET EVALUATION SUMMARY (N=270)")
    print("=" * 60)
    
    comp_rows = []
    for name, res in test_evaluations.items():
        comp_rows.append({
            "Model": name,
            "CV_Macro_F1": cv_results[name]["cv_f1_macro_mean"],
            "CV_F1_Std": cv_results[name]["cv_f1_macro_std"],
            "CV_Accuracy": cv_results[name]["cv_accuracy_mean"],
            "Test_Accuracy": res["test_accuracy"],
            "Test_Macro_F1": res["test_f1_macro"],
            "Test_Precision": res["test_precision_macro"],
            "Test_Recall": res["test_recall_macro"]
        })
        print(f"{name:32s} | Acc: {res['test_accuracy']:.4f} | Macro F1: {res['test_f1_macro']:.4f} | Prec: {res['test_precision_macro']:.4f} | Rec: {res['test_recall_macro']:.4f}")
        
    comp_df = pd.DataFrame(comp_rows)
    comp_csv_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    comp_df.to_csv(comp_csv_path, index=False)
    print(f"\nModel comparison metrics saved to: {comp_csv_path}")

    # Select Champion Model by Macro F1
    champion_name = max(test_evaluations.keys(), key=lambda k: test_evaluations[k]["test_f1_macro"])
    champion_model = trained_models[champion_name]
    print(f"Champion Model Selected: '{champion_name}' (Test Macro F1 = {test_evaluations[champion_name]['test_f1_macro']:.4f})")

    # 6. Save Model Comparison Visualization
    plt.figure(figsize=(10, 5))
    plot_df = comp_df.copy()
    plot_df["Model_Short"] = plot_df["Model"].str.replace(" Classifier", "").str.replace(" (Baseline)", "").str.replace(" (RBF)", "")
    melted = pd.melt(plot_df, id_vars=["Model_Short"], value_vars=["CV_Macro_F1", "Test_Macro_F1", "Test_Accuracy"], var_name="Metric", value_name="Score")
    
    ax = sns.barplot(data=melted, x="Model_Short", y="Score", hue="Metric", palette="Blues_d")
    plt.title("Model Comparison: 5-Fold CV vs Held-Out Test Performance", fontsize=12, fontweight="bold")
    plt.ylim(0.70, 1.02)
    plt.xlabel("Model Architecture", fontweight="bold")
    plt.ylabel("Performance Score (0 - 1.0)", fontweight="bold")
    
    for p in ax.patches:
        h = p.get_height()
        if h > 0.05:
            ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h),
                        ha='center', va='bottom', fontsize=8.5, xytext=(0, 3), textcoords='offset points')
                        
    plt.tight_layout()
    comp_plot_path = os.path.join(RESULTS_DIR, "model_comparison_metrics.png")
    plt.savefig(comp_plot_path, dpi=200)
    plt.close()

    # 7. Save Champion Confusion Matrix Plot
    classes = ["Suitable", "Partially Suitable", "Unsuitable"]
    cm = np.array(test_evaluations[champion_name]["confusion_matrix"])
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix: {champion_name}\n(Held-Out Test Split, N={len(y_test)})", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label", fontweight="bold")
    plt.ylabel("Ground Truth Label", fontweight="bold")
    plt.tight_layout()
    cm_plot_path = os.path.join(RESULTS_DIR, "model_confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()

    # 8. Feature Importances Extraction
    feat_importance_dict = {}
    if hasattr(champion_model, "feature_importances_"):
        importances = champion_model.feature_importances_
        sorted_indices = np.argsort(importances)[::-1]
        for idx in sorted_indices:
            feat_importance_dict[FEATURE_NAMES[idx]] = round(float(importances[idx]), 4)
            
        plt.figure(figsize=(9, 5))
        top_feats = list(feat_importance_dict.keys())[:12]
        top_vals = [feat_importance_dict[k] for k in top_feats]
        sns.barplot(x=top_vals, y=top_feats, palette="viridis")
        plt.title(f"Feature Importances ({champion_name})", fontsize=12, fontweight="bold")
        plt.xlabel("Gini Importance", fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "feature_importances.png"), dpi=200)
        plt.close()

    # 9. Serialize Trained Pipeline & Champion Model using Joblib
    pipe_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    model_path = os.path.join(MODELS_DIR, "suitability_classifier.joblib")
    joblib.dump(pipeline, pipe_path)
    joblib.dump(champion_model, model_path)
    print(f"\n[Joblib] Saved feature pipeline to: {pipe_path}")
    print(f"[Joblib] Saved champion classifier to: {model_path}")
    
    # 10. Record Experiment Metadata & JSON Logs
    exp_log = {
        "experiment_name": "CampusPe Resume Suitability Model Selection",
        "random_state": SEED,
        "dataset_used": data_path,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "cross_validation_strategy": "5-Fold StratifiedKFold",
        "models_evaluated": list(models.keys()),
        "champion_model": champion_name,
        "champion_test_metrics": {
            "accuracy": test_evaluations[champion_name]["test_accuracy"],
            "macro_f1": test_evaluations[champion_name]["test_f1_macro"],
            "macro_precision": test_evaluations[champion_name]["test_precision_macro"],
            "macro_recall": test_evaluations[champion_name]["test_recall_macro"]
        },
        "cv_performance_summary": cv_results,
        "test_performance_summary": test_evaluations,
        "feature_importances": feat_importance_dict
    }
    
    meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(exp_log, f, indent=2)
        
    log_path = os.path.join(RESULTS_DIR, "experiment_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(exp_log, f, indent=2)
        
    print(f"Experiment log written to: {log_path}")
    print(f"Model metadata written to: {meta_path}")

    # Detailed Predictions for Error Analysis
    df_test_saved = df_test.copy()
    df_test_saved["predicted_suitability"] = champion_model.predict(X_test_feat)
    probs = champion_model.predict_proba(X_test_feat)
    for i, cls in enumerate(champion_model.classes_):
        df_test_saved[f"prob_{cls}"] = probs[:, i]
    test_pred_path = os.path.join(RESULTS_DIR, "test_predictions_detailed.csv")
    df_test_saved.to_csv(test_pred_path, index=False)
    print(f"Detailed test predictions saved to: {test_pred_path}")
    
    return exp_log

if __name__ == "__main__":
    train_and_evaluate()
