# ─────────────────────────────────────────────────────────────
# 02_preprocess.py  —  Feature Engineering
# Run: python 02_preprocess.py
# ─────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import os

BASE_DIR      = "/Users/abhisheaksingh/Desktop/documents 09oct2024/Predictive maintenance folder"
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

def load_data():
    telemetry = pd.read_csv(os.path.join(BASE_DIR, "PdM_telemetry.csv"), parse_dates=["datetime"])
    errors    = pd.read_csv(os.path.join(BASE_DIR, "PdM_errors.csv"),    parse_dates=["datetime"])
    failures  = pd.read_csv(os.path.join(BASE_DIR, "PdM_failures.csv"),  parse_dates=["datetime"])
    maint     = pd.read_csv(os.path.join(BASE_DIR, "PdM_maint.csv"),     parse_dates=["datetime"])
    machines  = pd.read_csv(os.path.join(BASE_DIR, "PdM_machines.csv"))
    return telemetry, errors, failures, maint, machines

def build_telemetry_features(telemetry):
    print("  Building rolling sensor features...")
    sensors = ["volt", "rotate", "pressure", "vibration"]
    telemetry = telemetry.sort_values(["machineID", "datetime"])
    for window in [3, 24]:
        for sensor in sensors:
            grp = telemetry.groupby("machineID")[sensor]
            telemetry[f"{sensor}_mean_{window}h"] = grp.transform(
                lambda x: x.rolling(window, min_periods=1).mean())
            telemetry[f"{sensor}_std_{window}h"]  = grp.transform(
                lambda x: x.rolling(window, min_periods=1).std().fillna(0))
    return telemetry

def build_error_features(telemetry, errors):
    print("  Building error count features...")
    error_dummies = pd.get_dummies(errors.set_index(["machineID", "datetime"])["errorID"])
    error_dummies = error_dummies.reset_index()
    merged = telemetry[["machineID", "datetime"]].copy()
    for col in ["error1","error2","error3","error4","error5"]:
        if col not in error_dummies.columns:
            error_dummies[col] = 0
    for err in ["error1","error2","error3","error4","error5"]:
        tmp = error_dummies[["machineID","datetime",err]].groupby(
            ["machineID","datetime"])[err].sum().reset_index()
        merged = merged.merge(tmp, on=["machineID","datetime"], how="left")
        merged[err] = merged[err].fillna(0)
        merged[f"{err}_count_24h"] = (
            merged.groupby("machineID")[err]
            .transform(lambda x: x.rolling(24, min_periods=1).sum()))
        merged.drop(columns=[err], inplace=True)
    telemetry = telemetry.merge(
        merged.drop_duplicates(["machineID","datetime"]),
        on=["machineID","datetime"], how="left")
    error_cols = [f"error{i}_count_24h" for i in range(1,6)]
    telemetry[error_cols] = telemetry[error_cols].fillna(0)
    return telemetry

def build_maintenance_features(telemetry, maint):
    print("  Building maintenance features...")
    for comp in ["comp1","comp2","comp3","comp4"]:
        comp_maint = maint[maint["comp"]==comp][["machineID","datetime"]].copy()
        comp_maint = comp_maint.sort_values(["machineID","datetime"])
        merged = telemetry[["machineID","datetime"]].merge(
            comp_maint.rename(columns={"datetime":"maint_time"}),
            on="machineID", how="left")
        merged = merged[merged["maint_time"] <= merged["datetime"]]
        merged = merged.sort_values("maint_time").groupby(
            ["machineID","datetime"]).last().reset_index()
        merged[f"hours_since_{comp}"] = (
            (merged["datetime"] - merged["maint_time"]).dt.total_seconds() / 3600)
        telemetry = telemetry.merge(
            merged[["machineID","datetime",f"hours_since_{comp}"]],
            on=["machineID","datetime"], how="left")
        telemetry[f"hours_since_{comp}"] = telemetry[f"hours_since_{comp}"].fillna(9999)
    return telemetry

def build_labels(telemetry, failures, horizon_hours=24):
    print(f"  Building labels (horizon={horizon_hours}h)...")
    telemetry["label"] = 0
    for _, row in failures.iterrows():
        mask = (
            (telemetry["machineID"] == row["machineID"]) &
            (telemetry["datetime"] >= row["datetime"] - pd.Timedelta(hours=horizon_hours)) &
            (telemetry["datetime"] <  row["datetime"]))
        telemetry.loc[mask, "label"] = 1
    pos = telemetry["label"].sum()
    print(f"  Labels: {pos:,} positive ({pos/len(telemetry)*100:.2f}%), "
          f"{len(telemetry)-pos:,} negative")
    return telemetry

def build_features(horizon_hours=24):
    print("Loading data...")
    telemetry, errors, failures, maint, machines = load_data()
    print("Engineering features...")
    telemetry = build_telemetry_features(telemetry)
    telemetry = build_error_features(telemetry, errors)
    telemetry = build_maintenance_features(telemetry, maint)
    telemetry = telemetry.merge(machines, on="machineID", how="left")
    telemetry["model_enc"] = telemetry["model"].astype("category").cat.codes
    telemetry = build_labels(telemetry, failures, horizon_hours)
    out_path  = os.path.join(PROCESSED_DIR, "features.parquet")
    telemetry.to_parquet(out_path, index=False)
    print(f"\n✅ Saved → {out_path}")
    print(f"   Shape: {telemetry.shape}")
    return telemetry

if __name__ == "__main__":
    build_features()
