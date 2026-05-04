# ─────────────────────────────────────────────────────────────
# 03_train.py  —  Model Training & Evaluation
# Run: python 03_train.py
# ─────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import os, joblib, json

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (classification_report, roc_auc_score,
                                     confusion_matrix, average_precision_score)
from xgboost import XGBClassifier

BASE_DIR      = "/Users/abhisheaksingh/Desktop/documents 09oct2024/Predictive maintenance folder"
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
MODEL_DIR     = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_PATH = os.path.join(PROCESSED_DIR, "features.parquet")

FEATURE_COLS = [
    "volt","rotate","pressure","vibration",
    "volt_mean_3h","volt_std_3h","volt_mean_24h","volt_std_24h",
    "rotate_mean_3h","rotate_std_3h","rotate_mean_24h","rotate_std_24h",
    "pressure_mean_3h","pressure_std_3h","pressure_mean_24h","pressure_std_24h",
    "vibration_mean_3h","vibration_std_3h","vibration_mean_24h","vibration_std_24h",
    "error1_count_24h","error2_count_24h","error3_count_24h",
    "error4_count_24h","error5_count_24h",
    "hours_since_comp1","hours_since_comp2","hours_since_comp3","hours_since_comp4",
    "model_enc","age",
]
TARGET = "label"

def train():
    print("Loading feature matrix...")
    df = pd.read_parquet(FEATURE_PATH).dropna(subset=FEATURE_COLS)
    print(f"  Shape: {df.shape}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(df, groups=df["machineID"]))
    train_df, test_df   = df.iloc[train_idx], df.iloc[test_idx]

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET]
    X_test,  y_test  = test_df[FEATURE_COLS],  test_df[TARGET]
    print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")
    print(f"  Train positives: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    print(f"  Test  positives: {y_test.sum()}  ({y_test.mean()*100:.2f}%)")

    scaler          = StandardScaler()
    X_train_sc      = scaler.fit_transform(X_train)
    X_test_sc       = scaler.transform(X_test)
    scale_pos_weight = (y_train==0).sum() / (y_train==1).sum()
    print(f"\n  Class imbalance ratio: {scale_pos_weight:.1f}x")

    print("\nTraining XGBoost...")
    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    model.fit(X_train_sc, y_train,
              eval_set=[(X_test_sc, y_test)], verbose=50)

    y_pred      = model.predict(X_test_sc)
    y_pred_prob = model.predict_proba(X_test_sc)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_prob)
    pr_auc  = average_precision_score(y_test, y_pred_prob)
    cm      = confusion_matrix(y_test, y_pred)

    print("\n" + "═"*50)
    print("📊 MODEL EVALUATION")
    print("═"*50)
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  PR-AUC  : {pr_auc:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['No Failure','Failure'])}")

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    print("Top 15 Features:\n", importances.nlargest(15).to_string())

    # Save
    joblib.dump(model,  os.path.join(MODEL_DIR, "xgb_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    # Save test split indices for dashboard (avoids recomputing on full data)
    test_df[["machineID","datetime"] + FEATURE_COLS + [TARGET]].to_parquet(
        os.path.join(PROCESSED_DIR, "test_set.parquet"), index=False)

    metrics = {
        "roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4),
        "n_train": int(X_train.shape[0]), "n_test": int(X_test.shape[0]),
        "feature_cols": FEATURE_COLS,
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    importances.reset_index().rename(columns={"index":"feature", 0:"importance"}).to_csv(
        os.path.join(MODEL_DIR, "feature_importance.csv"), index=False)

    print(f"\n✅ Model  → {MODEL_DIR}/xgb_model.pkl")
    print(f"✅ Scaler → {MODEL_DIR}/scaler.pkl")
    print(f"✅ Metrics→ {MODEL_DIR}/metrics.json")

if __name__ == "__main__":
    train()
