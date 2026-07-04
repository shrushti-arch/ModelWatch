"""
Live dashboard. Run with: streamlit run src/modelwatch/dashboard/app.py
"""
import time

import pandas as pd
import streamlit as st

from modelwatch.config import get_settings
from modelwatch.db.repository import get_latest_drift_run, get_recent_predictions
from modelwatch.db.session import SessionLocal, init_db

settings = get_settings()
init_db()

st.set_page_config(page_title="ModelWatch", layout="wide")
st.title("ModelWatch — model monitoring dashboard")

db = SessionLocal()
try:
    predictions = get_recent_predictions(db, limit=500)
    latest_drift = get_latest_drift_run(db)
finally:
    db.close()

if not predictions:
    st.info("No predictions logged yet. Start the API and run scripts/generate_traffic.py.")
    st.stop()

pred_df = pd.DataFrame(
    [
        {
            "time": pd.to_datetime(p.timestamp, unit="s"),
            "latency_ms": p.latency_ms,
            "prediction": p.prediction,
            "probability": p.probability,
        }
        for p in predictions
    ]
).sort_values("time")

col1, col2, col3 = st.columns(3)
col1.metric("Total requests logged", len(pred_df))
col2.metric("Avg latency (ms)", f"{pred_df['latency_ms'].mean():.1f}")
col3.metric("p95 latency (ms)", f"{pred_df['latency_ms'].quantile(0.95):.1f}")

st.subheader("Request latency over time")
st.line_chart(pred_df.set_index("time")["latency_ms"])

st.subheader("Request volume (rolling count)")
pred_df["count"] = 1
st.line_chart(pred_df.set_index("time")["count"].rolling(10).count())

st.subheader("Drift scores (PSI) — latest check")
if latest_drift:
    drift_df = pd.DataFrame(
        [{"feature_name": d.feature_name, "psi": d.psi, "is_alert": d.is_alert}
         for d in latest_drift]
    ).sort_values("psi", ascending=False)

    alerts = drift_df[drift_df["is_alert"]]
    if len(alerts) > 0:
        st.error(f"Drift alert: {len(alerts)} feature(s) over threshold "
                  f"({settings.drift_alert_threshold})")
        st.dataframe(alerts[["feature_name", "psi"]], hide_index=True)
    else:
        st.success("No features currently over the drift threshold")

    st.subheader("Latest PSI by feature (top 10)")
    st.bar_chart(drift_df.head(10).set_index("feature_name")["psi"])
else:
    st.info(f"No drift checks run yet. Run the drift job once you have "
            f"{settings.drift_min_samples}+ logged predictions: "
            f"python -m modelwatch.jobs.drift_check")

st.caption("Auto-refreshing every 5s")
time.sleep(5)
st.rerun()
