"""Interactive Streamlit dashboard for the trained HAR KNN model."""
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    MODEL_PATH, METRICS_PATH, CLASS_REPORT_PATH,
    CONFUSION_MATRIX_PATH, CLASS_METRICS_PATH, CV_SCORE_PATH
)
from src.data_loader import load_split

st.set_page_config(
    page_title="Human Activity Recognition | KNN",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Human Activity Recognition")
st.caption("K-Nearest Neighbors · Model optimization · UCI Smartphone Sensor Dataset")

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def get_test_data():
    return load_split("test")

model = get_model()

if model is None:
    st.error("Trained model not found. Run `python -m src.train` first.")
    st.stop()

if not METRICS_PATH.exists():
    st.error("Evaluation files are missing. Run `python -m src.train` first.")
    st.stop()

with open(METRICS_PATH, encoding="utf-8") as f:
    metrics = json.load(f)

X_test, y_test, _ = get_test_data()

st.sidebar.header("Dashboard navigation")
page = st.sidebar.radio(
    "Choose a view",
    ["Overview", "Model evaluation", "Try a prediction", "Upload feature data"]
)

if page == "Overview":
    st.subheader("Model performance at a glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("Macro F1", f"{metrics['macro_f1']:.2%}")
    c3.metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.2%}")
    c4.metric("Features", metrics["n_features"])

    st.markdown(
        """
        This application predicts one of six activities from a window of
        smartphone inertial-sensor measurements. The supplied UCI dataset
        contains pre-engineered time- and frequency-domain features.
        """
    )
    st.info(
        "The model expects all 561 feature columns in the original UCI "
        "feature order. It does not take raw accelerometer time-series "
        "samples directly."
    )

    st.markdown("### Dataset split")
    split_df = pd.DataFrame({
        "Split": ["Training", "Test"],
        "Observations": [metrics["n_train"], metrics["n_test"]]
    })
    fig = px.bar(
        split_df, x="Split", y="Observations", text="Observations",
        title="Official participant-independent dataset split"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Activity distribution in test data")
    dist = y_test.value_counts().rename_axis("Activity").reset_index(name="Count")
    fig = px.bar(
        dist, x="Activity", y="Count", color="Activity",
        title="Test-set activity distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

elif page == "Model evaluation":
    st.subheader("Test-set evaluation")
    st.write("The test set is held out from hyperparameter selection.")

    if CONFUSION_MATRIX_PATH.exists():
        st.image(str(CONFUSION_MATRIX_PATH), caption="Confusion matrix")
    if CLASS_METRICS_PATH.exists():
        st.image(str(CLASS_METRICS_PATH), caption="Per-class precision, recall and F1")
    if CV_SCORE_PATH.exists():
        st.image(str(CV_SCORE_PATH), caption="Top cross-validation candidates")

    if CLASS_REPORT_PATH.exists():
        st.markdown("### Classification report")
        report = pd.read_csv(CLASS_REPORT_PATH, index_col=0)
        st.dataframe(report.style.format("{:.3f}"), use_container_width=True)

    st.markdown("### Selected hyperparameters")
    st.json(metrics["best_params"])

elif page == "Try a prediction":
    st.subheader("Predict an example from the held-out test set")
    st.write(
        "Choose a test observation. The app submits its 561 sensor-derived "
        "features to the trained model."
    )
    sample_index = st.number_input(
        "Test observation index",
        min_value=0,
        max_value=len(X_test) - 1,
        value=0,
        step=1
    )
    if st.button("Predict activity", type="primary"):
        row = X_test.iloc[[int(sample_index)]]
        prediction = model.predict(row)[0]
        actual = y_test.iloc[int(sample_index)]
        st.metric("Predicted activity", prediction)
        st.write(f"**Actual activity:** {actual}")
        if prediction == actual:
            st.success("Correct prediction for this test observation.")
        else:
            st.warning("The model's prediction differs from the true label.")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            probability_df = pd.DataFrame({
                "Activity": model.classes_,
                "Probability": probabilities
            }).sort_values("Probability", ascending=False)
            fig = px.bar(
                probability_df, x="Activity", y="Probability",
                title="Predicted class probabilities",
                range_y=[0, 1], color="Activity"
            )
            st.plotly_chart(fig, use_container_width=True)

elif page == "Upload feature data":
    st.subheader("Upload a CSV containing HAR feature rows")
    st.write(
        "Upload a CSV with exactly the 561 feature columns, using the "
        "same names and order as the UCI `features.txt` file. Do not include "
        "the activity label or subject ID columns."
    )
    uploaded = st.file_uploader("Choose feature CSV", type=["csv"])
    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
            expected = list(X_test.columns)
            if list(input_df.columns) != expected:
                missing = [c for c in expected if c not in input_df.columns]
                extra = [c for c in input_df.columns if c not in expected]
                st.error(
                    "Column mismatch. The uploaded file must have the exact "
                    "561 feature columns in the correct order."
                )
                if missing:
                    st.write("Missing columns:", missing[:20])
                if extra:
                    st.write("Unexpected columns:", extra[:20])
            elif input_df.isna().any().any():
                st.error("Uploaded data contains missing values.")
            else:
                predictions = model.predict(input_df)
                result = input_df.copy()
                result.insert(0, "predicted_activity", predictions)
                st.success(f"Predicted activities for {len(result)} row(s).")
                st.dataframe(result[["predicted_activity"]], use_container_width=True)
                st.download_button(
                    "Download predictions",
                    result[["predicted_activity"]].to_csv(index=False),
                    file_name="har_predictions.csv",
                    mime="text/csv"
                )
        except Exception as exc:
            st.error(f"Could not process uploaded file: {exc}")

st.divider()
st.caption(
    "Dataset: UCI Human Activity Recognition Using Smartphones. "
    "Research/educational demonstration; not a medical or safety-critical system."
)
