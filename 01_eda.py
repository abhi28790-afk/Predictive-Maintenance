# ─────────────────────────────────────────────────────────────
# 01_eda.py  —  Exploratory Data Analysis
# Run: python 01_eda.py
# ─────────────────────────────────────────────────────────────
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = "/Users/abhisheaksingh/Desktop/documents 09oct2024/Predictive maintenance folder"
PLOT_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────
print("Loading data...")
telemetry = pd.read_csv(os.path.join(BASE_DIR, "PdM_telemetry.csv"), parse_dates=["datetime"])
errors    = pd.read_csv(os.path.join(BASE_DIR, "PdM_errors.csv"),    parse_dates=["datetime"])
failures  = pd.read_csv(os.path.join(BASE_DIR, "PdM_failures.csv"),  parse_dates=["datetime"])
maint     = pd.read_csv(os.path.join(BASE_DIR, "PdM_maint.csv"),     parse_dates=["datetime"])
machines  = pd.read_csv(os.path.join(BASE_DIR, "PdM_machines.csv"))
print("✅ All files loaded.\n")

# ── Overview ──────────────────────────────────────────────────
for name, df in [("Telemetry", telemetry), ("Errors", errors),
                 ("Failures", failures), ("Maintenance", maint), ("Machines", machines)]:
    print(f"{'─'*40}\n📄 {name}  shape: {df.shape}")
    print(df.head(2), "\n")

# ── Missing values ────────────────────────────────────────────
print("Missing values:")
for name, df in [("Telemetry", telemetry), ("Errors", errors),
                 ("Failures", failures), ("Maintenance", maint), ("Machines", machines)]:
    print(f"  {name}: {df.isnull().sum().sum()}")

print("\nFailure counts:\n", failures["failure"].value_counts())
print("\nError counts:\n",   errors["errorID"].value_counts())
print("\nSensor summary:\n", telemetry[["volt","rotate","pressure","vibration"]].describe().round(2))

# ── Plots ─────────────────────────────────────────────────────
sensors = ["volt", "rotate", "pressure", "vibration"]
colors  = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

# Failure by component
fig, ax = plt.subplots(figsize=(7, 4))
failures["failure"].value_counts().plot(kind="bar", color="#4C72B0", edgecolor="black", ax=ax)
ax.set_title("Failure Count by Component", fontsize=14, fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR, "failure_distribution.png"), dpi=150)
plt.show(); print("✅ failure_distribution.png")

# Sensor distributions
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, sensor, color in zip(axes.flatten(), sensors, colors):
    telemetry[sensor].hist(bins=60, ax=ax, color=color, edgecolor="white", alpha=0.85)
    ax.set_title(f"Distribution: {sensor}", fontweight="bold")
plt.suptitle("Telemetry Sensor Distributions", fontsize=15, fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR, "sensor_distributions.png"), dpi=150)
plt.show(); print("✅ sensor_distributions.png")

# Monthly failures
failures["month"] = failures["datetime"].dt.to_period("M")
fig, ax = plt.subplots(figsize=(12, 4))
failures.groupby("month").size().plot(ax=ax, color="#C44E52", linewidth=2, marker="o", markersize=4)
ax.set_title("Monthly Failure Count Over Time", fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR, "monthly_failures.png"), dpi=150)
plt.show(); print("✅ monthly_failures.png")

print(f"\n✅ EDA complete! Plots saved → {PLOT_DIR}")
