# ─────────────────────────────────────────────────────────────
# app.py  —  Streamlit Predictive Maintenance Dashboard
# Run: streamlit run app.py
# ─────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🔧", layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR     = "/Users/abhisheaksingh/Desktop/documents 09oct2024/Predictive maintenance folder"
MODEL_PATH   = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
SCALER_PATH  = os.path.join(BASE_DIR, "models", "scaler.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
FEATURE_PATH = os.path.join(BASE_DIR, "processed", "features.parquet")
IMPORTANCE_PATH = os.path.join(BASE_DIR, "models", "feature_importance.csv")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

@st.cache_data
def load_data():
    df = pd.read_parquet(FEATURE_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df

@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)

@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH).sort_values("importance", ascending=False)

model, scaler = load_model()
df            = load_data()
metrics       = load_metrics()
importance_df = load_importance()
FEATURE_COLS  = metrics["feature_cols"]
TARGET        = "label"

st.sidebar.title("🔧 PdM Dashboard")
st.sidebar.markdown("**Microsoft Azure Predictive Maintenance**")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "📊 Fleet Overview",
    "🖥️ Machine Monitor",
    "⚠️ Risk Predictor",
    "📈 Model Performance",
])

machine_ids      = sorted(df["machineID"].unique())
selected_machine = st.sidebar.selectbox("Select Machine", machine_ids)

st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** XGBoost Classifier")
st.sidebar.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
st.sidebar.metric("PR-AUC",  f"{metrics['pr_auc']:.4f}")
st.sidebar.metric("Train Rows", f"{metrics['n_train']:,}")
st.sidebar.markdown("---")
st.sidebar.caption("Built by Abhishek Singh Bhadouria")

if page == "📊 Fleet Overview":
    st.title("📊 Fleet Overview")
    failure_rows = df[df[TARGET]==1]
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Machines",          df["machineID"].nunique())
    c2.metric("Machines in Risk Window", failure_rows["machineID"].nunique())
    c3.metric("Failure-Window Rows",     f"{failure_rows.shape[0]:,}")
    c4.metric("Failure Rate",            f"{df[TARGET].mean()*100:.2f}%")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Failures Over Time")
        tmp = df.copy()
        tmp["month"] = tmp["datetime"].dt.to_period("M").astype(str)
        monthly = tmp[tmp[TARGET]==1].groupby("month").size().reset_index(name="failures")
        fig = px.bar(monthly, x="month", y="failures", color="failures",
                     color_continuous_scale="Reds")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Failure Events by Component")
        comp_data = pd.DataFrame({"Component":["comp1","comp2","comp3","comp4"],
                                  "Failures":[192,259,131,179]})
        fig = px.pie(comp_data, names="Component", values="Failures",
                     color_discrete_sequence=px.colors.qualitative.Set2, hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Fleet-wide Sensor Distribution")
    sensors = ["volt","rotate","pressure","vibration"]
    sensor_stats = df.groupby("machineID")[sensors].mean().reset_index()
    colors = ["#4C72B0","#DD8452","#55A868","#C44E52"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[s.capitalize() for s in sensors])
    for sensor, color, (r,c) in zip(sensors, colors, [(1,1),(1,2),(2,1),(2,2)]):
        fig.add_trace(go.Box(y=sensor_stats[sensor], name=sensor,
                             marker_color=color, boxmean=True), row=r, col=c)
    fig.update_layout(height=450, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

elif page == "🖥️ Machine Monitor":
    st.title(f"🖥️ Machine {selected_machine} — Sensor Monitor")
    mdf = df[df["machineID"]==selected_machine].sort_values("datetime")
    c1,c2,c3 = st.columns(3)
    c1.metric("Model",           mdf["model"].iloc[0])
    c2.metric("Age (yrs)",       int(mdf["age"].iloc[0]))
    c3.metric("Failure Windows", int(mdf[TARGET].sum()))
    st.markdown("---")
    min_date = mdf["datetime"].min().date()
    max_date = mdf["datetime"].max().date()
    date_range = st.slider("Date Range", min_value=min_date, max_value=max_date,
                            value=(min_date, max_date))
    mdf = mdf[(mdf["datetime"].dt.date >= date_range[0]) &
              (mdf["datetime"].dt.date <= date_range[1])]
    sensors = ["volt","rotate","pressure","vibration"]
    selected_sensors = st.multiselect("Sensors to Plot", sensors, default=sensors)
    if selected_sensors:
        colors = ["#4C72B0","#DD8452","#55A868","#C44E52"]
        fig = make_subplots(rows=len(selected_sensors), cols=1, shared_xaxes=True,
                            subplot_titles=[s.capitalize() for s in selected_sensors])
        for i, (sensor, color) in enumerate(zip(selected_sensors, colors), start=1):
            fig.add_trace(go.Scatter(x=mdf["datetime"], y=mdf[sensor], mode="lines",
                                     name=sensor, line=dict(color=color, width=1)), row=i, col=1)
            for ft in mdf[mdf[TARGET]==1]["datetime"][::24]:
                fig.add_vline(x=ft, line_dash="dash", line_color="red", opacity=0.3, row=i, col=1)
        fig.update_layout(height=150*len(selected_sensors)+100,
                          title_text="Sensor Readings (red = failure window)")
        st.plotly_chart(fig, use_container_width=True)
    roll_cols = [f"{s}_mean_24h" for s in sensors] + [f"{s}_std_24h" for s in sensors]
    st.subheader("24h Rolling Statistics")
    st.dataframe(mdf[roll_cols].tail(24).describe().round(3), use_container_width=True)

elif page == "⚠️ Risk Predictor":
    st.title("⚠️ Failure Risk Predictor")
    mdf = df[df["machineID"]==selected_machine].sort_values("datetime")
    timestamps = mdf["datetime"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    selected_ts = st.selectbox("Select Timestamp (last 200)", timestamps[-200:])
    row = mdf[mdf["datetime"].dt.strftime("%Y-%m-%d %H:%M") == selected_ts]
    if not row.empty:
        X    = row[FEATURE_COLS].values
        X_sc = scaler.transform(X)
        prob = model.predict_proba(X_sc)[0][1]
        pred = model.predict(X_sc)[0]
        true_lbl = row[TARGET].values[0]
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=prob*100,
            title={"text":"Failure Probability (%)"},
            delta={"reference":50},
            gauge={"axis":{"range":[0,100]},
                   "bar":{"color":"#C44E52" if prob>0.5 else "#55A868"},
                   "steps":[{"range":[0,30],"color":"#d4edda"},
                             {"range":[30,60],"color":"#fff3cd"},
                             {"range":[60,100],"color":"#f8d7da"}],
                   "threshold":{"line":{"color":"red","width":4},"thickness":0.75,"value":50}},
        ))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
        c1,c2,c3 = st.columns(3)
        c1.metric("Failure Probability", f"{prob*100:.1f}%")
        c2.metric("Model Prediction", "🔴 FAILURE" if pred==1 else "🟢 NORMAL")
        c3.metric("Actual Label",     "🔴 FAILURE" if true_lbl==1 else "🟢 NORMAL")
        st.markdown("---")
        st.subheader("Feature Values at this Timestamp")
        feat_df = pd.DataFrame({"Feature":FEATURE_COLS,"Value":X[0]})
        st.dataframe(feat_df.set_index("Feature").T.round(3), use_container_width=True)
    st.markdown("---")
    st.subheader("Fleet Risk Heatmap — Latest Reading per Machine")
    with st.spinner("Computing fleet risk..."):
        latest = df.sort_values("datetime").groupby("machineID").last().reset_index()
        latest["risk_pct"] = model.predict_proba(
            scaler.transform(latest[FEATURE_COLS].values))[:,1] * 100
        latest["risk_label"] = pd.cut(latest["risk_pct"],
                                      bins=[0,30,60,100], labels=["Low","Medium","High"])
    fig = px.scatter(latest, x="machineID", y="risk_pct", color="risk_label",
                     color_discrete_map={"Low":"#55A868","Medium":"#DD8452","High":"#C44E52"},
                     size="risk_pct", hover_data=["model","age"],
                     title="Current Failure Risk per Machine")
    fig.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="Threshold")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("🚨 Top 10 Highest Risk Machines")
    top10 = latest.nlargest(10,"risk_pct")[["machineID","model","age","risk_pct","risk_label"]]
    top10["risk_pct"] = top10["risk_pct"].round(2)
    st.dataframe(top10.set_index("machineID"), use_container_width=True)

elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("ROC-AUC",    f"{metrics['roc_auc']:.4f}")
    c2.metric("PR-AUC",     f"{metrics['pr_auc']:.4f}")
    c3.metric("Train Rows", f"{metrics['n_train']:,}")
    c4.metric("Test Rows",  f"{metrics['n_test']:,}")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 15 Feature Importances")
        fig = px.bar(importance_df.head(15), x="importance", y="feature",
                     orientation="h", color="importance", color_continuous_scale="Blues")
        fig.update_layout(yaxis={"categoryorder":"total ascending"}, height=450)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Importance by Category")
        def categorise(f):
            if "error" in f:       return "Error Counts"
            if "mean"  in f:       return "Rolling Mean"
            if "std"   in f:       return "Rolling Std"
            if "hours_since" in f: return "Maintenance"
            return "Machine Info"
        importance_df["category"] = importance_df["feature"].apply(categorise)
        cat_sum = importance_df.groupby("category")["importance"].sum().reset_index()
        fig = px.pie(cat_sum, names="category", values="importance",
                     color_discrete_sequence=px.colors.qualitative.Set2, hole=0.4)
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Confusion Matrix (Test Set)")
    cm = np.array(metrics["confusion_matrix"])
    fig = px.imshow(cm, text_auto=True,
                    x=["Predicted: No Failure","Predicted: Failure"],
                    y=["Actual: No Failure","Actual: Failure"],
                    color_continuous_scale="Blues")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("Model Configuration")
    st.json({
        "Algorithm":"XGBoost Classifier", "n_estimators":300,
        "max_depth":6, "learning_rate":0.05,
        "scale_pos_weight":"~49.4 (98/2 imbalance)",
        "Train/Test split":"GroupShuffleSplit by machineID",
        "Prediction horizon":"24 hours ahead",
        "Total features": len(FEATURE_COLS),
        "Dataset":"Microsoft Azure Predictive Maintenance (Kaggle)",
    })
