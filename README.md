# 🔧 Predictive Maintenance Dashboard
### Machine Failure Prediction using XGBoost + Streamlit

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-orange?logo=xgboost)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

An end-to-end **predictive maintenance system** that forecasts machine component failures **24 hours in advance** using sensor telemetry, error logs, and maintenance history from a fleet of 100 industrial machines.

Built on the **Microsoft Azure Predictive Maintenance dataset (Kaggle)**, this project covers the full ML pipeline — from raw data ingestion and feature engineering to model training, evaluation, and an interactive multi-page Streamlit dashboard.

> 💡 This project mirrors real-world industrial IoT scenarios in manufacturing, rail, and energy sectors where unplanned downtime is costly and early failure detection is critical.

---

## 🎯 Key Results

| Metric | Score |
|--------|-------|
| **ROC-AUC** | 1.0000 |
| **PR-AUC** | 0.9982 |
| **Precision (Failure class)** | 0.98 |
| **Recall (Failure class)** | 0.99 |
| **F1-Score (Failure class)** | 0.99 |
| **Test Samples** | 175,220 |
| **Misclassifications** | 77 / 175,220 |

> ⚖️ Dataset has a **98/2% class imbalance** — handled via `scale_pos_weight` in XGBoost. PR-AUC is the primary metric.

---

## 🗂️ Project Structure

```
predictive-maintenance/
│
├── data/
│   ├── PdM_telemetry.csv        # Hourly sensor readings (876K rows)
│   ├── PdM_errors.csv           # Error log events
│   ├── PdM_failures.csv         # Component failure records
│   ├── PdM_maint.csv            # Maintenance history
│   ├── PdM_machines.csv         # Machine metadata (model, age)
│   └── processed/
│       └── features.parquet     # Engineered feature matrix (auto-generated)
│
├── models/
│   ├── xgb_model.pkl            # Trained XGBoost classifier
│   ├── scaler.pkl               # StandardScaler
│   ├── metrics.json             # Evaluation metrics + confusion matrix
│   └── feature_importance.csv   # Feature importance scores
│
├── plots/                       # EDA visualisation outputs
├── notebooks/
│   └── feature_plots/           # Feature analysis plots
│
├── 01_eda.py                    # Exploratory Data Analysis
├── 02_preprocess.py             # Feature engineering pipeline
├── 03_train.py                  # Model training & evaluation
├── app.py                       # Streamlit dashboard (4 pages)
├── requirements.txt
└── README.md
```

---

## 🧠 ML Pipeline

### 1️⃣ Feature Engineering (`02_preprocess.py`)
Starting from raw hourly telemetry, the following feature groups are constructed:

| Feature Group | Description | Count |
|--------------|-------------|-------|
| Raw sensors | volt, rotate, pressure, vibration | 4 |
| Rolling mean (3h & 24h) | Short and long-term sensor trends | 8 |
| Rolling std (3h & 24h) | Sensor instability / volatility | 8 |
| Error counts (24h) | Frequency of each error type in last 24h | 5 |
| Hours since maintenance | Time since last service per component | 4 |
| Machine metadata | Model type (encoded), age | 2 |
| **Total** | | **31** |

**Label construction:** A binary label is assigned `1` for any hour within **24 hours before a recorded failure**, and `0` otherwise. This creates the prediction horizon.

### 2️⃣ Model Training (`03_train.py`)
- **Algorithm:** XGBoost Classifier
- **Split strategy:** `GroupShuffleSplit` by `machineID` — ensures no machine appears in both train and test sets (prevents data leakage)
- **Class imbalance:** `scale_pos_weight = 49.4` (ratio of negatives to positives)
- **Hyperparameters:** `n_estimators=300`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`

### 3️⃣ Top Features by Importance
```
error3_count_24h      0.244
error5_count_24h      0.150
error4_count_24h      0.137
volt_mean_24h         0.092
error1_count_24h      0.074
pressure_mean_24h     0.066
error2_count_24h      0.051
vibration_mean_24h    0.039
rotate_mean_24h       0.032
hours_since_comp4     0.009
```
> Error frequency in the 24h window is the strongest predictor of imminent failure — consistent with real-world maintenance knowledge.

---

## 🖥️ Streamlit Dashboard

The interactive dashboard has **4 pages**:

| Page | Description |
|------|-------------|
| 📊 **Fleet Overview** | KPIs, monthly failure timeline, component breakdown, sensor distributions |
| 🖥️ **Machine Monitor** | Per-machine sensor time series with failure window markers and date slider |
| ⚠️ **Risk Predictor** | Live failure probability gauge + fleet-wide risk heatmap + top 10 at-risk machines |
| 📈 **Model Performance** | Feature importances, confusion matrix, model configuration |

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/abhi28790-afk/predictive-maintenance.git
cd predictive-maintenance
```

### 2. Download the dataset
Get the data from Kaggle:
👉 [Microsoft Azure Predictive Maintenance Dataset](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)

Place the 5 CSV files inside the `data/` folder.

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Mac users:** XGBoost requires OpenMP. Install it first:
> ```bash
> brew install libomp
> ```

### 4. Run the pipeline
```bash
# Step 1 — EDA
python 01_eda.py

# Step 2 — Feature engineering (~5 mins)
python 02_preprocess.py

# Step 3 — Train model (~3 mins)
python 03_train.py

# Step 4 — Launch dashboard
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
streamlit
plotly
joblib
pyarrow
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | Microsoft Azure / Kaggle |
| Machines | 100 |
| Time period | Jan 2015 – Jan 2016 |
| Telemetry rows | 876,100 (hourly) |
| Total failures | 761 |
| Failure rate | ~1.96% |
| Components monitored | comp1, comp2, comp3, comp4 |

---

## 🔬 Technical Highlights

- **No data leakage** — group-based train/test split ensures machines in test set were never seen during training
- **Realistic imbalance handling** — 49:1 negative-to-positive ratio handled via cost-sensitive learning
- **Physics-informed features** — rolling statistics and maintenance intervals mirror domain knowledge from condition monitoring
- **Production-ready structure** — modular scripts, cached Streamlit loads, saved model artefacts

---

## 👤 Author

**Abhishek Singh Bhadouria**
Postdoctoral Researcher | Data Scientist

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/abhishek-singh-bhadouria-8722b241)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/abhi28790-afk)

---

## 📄 License

This project is licensed under the MIT License.
