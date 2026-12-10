"""Interactive demo backed by the repository's public Telco churn dataset."""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "Telco Customer Churn" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "TechSupport", "PaymentMethod"]
FEATURES = NUMERIC + CATEGORICAL


@st.cache_resource
def load_demo():
    data = pd.read_csv(DATA, usecols=FEATURES + ["Churn"])
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna()
    labels = data["Churn"].eq("Yes").astype(int)
    train, holdout, y_train, y_holdout = train_test_split(
        data[FEATURES], labels, test_size=0.2, stratify=labels, random_state=42
    )
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    model.fit(train, y_train)
    probabilities = model.predict_proba(holdout)[:, 1]
    metrics = {
        "ROC AUC": roc_auc_score(y_holdout, probabilities),
        "Average precision": average_precision_score(y_holdout, probabilities),
    }
    return data, model, metrics, len(holdout)


def main():
    st.set_page_config(page_title="Churn Explorer", page_icon="📊", layout="wide")
    st.title("Churn Explorer")
    st.caption("Explore customer retention patterns in the Telco Customer Churn dataset.")
    data, model, metrics, holdout_size = load_demo()
    explore, score, methodology = st.tabs(["Explore cohorts", "Score a scenario", "Methodology"])

    with explore:
        st.header("Customer cohorts")
        contracts = sorted(data["Contract"].unique())
        selected = st.multiselect("Contract types", contracts, default=contracts)
        cohort = data.loc[data["Contract"].isin(selected)].copy()
        st.metric("Customers", f"{len(cohort):,}")
        if cohort.empty:
            st.info("Choose one or more contract types to view a cohort.")
        else:
            cohort["Churned"] = cohort["Churn"].eq("Yes")
            st.metric("Observed churn", f"{cohort['Churned'].mean():.1%}")
            comparison = cohort.groupby("Contract")["Churned"].mean().rename("Churn rate")
            st.bar_chart(comparison)
            st.dataframe(cohort.groupby("Contract").agg(
                Customers=("Churned", "size"), Churn_rate=("Churned", "mean")
            ))

    with score:
        st.header("Score a hypothetical customer")
        with st.form("scenario"):
            columns = st.columns(2)
            values = {
                "tenure": columns[0].number_input("Tenure (months)", min_value=0, max_value=120, value=12),
                "MonthlyCharges": columns[0].number_input("Monthly charges", min_value=0.0, value=65.0),
                "TotalCharges": columns[0].number_input("Total charged to date", min_value=0.0, value=780.0),
            }
            for feature in CATEGORICAL:
                label = {"Contract": "Contract", "InternetService": "Internet service", "TechSupport": "Technical support", "PaymentMethod": "Payment method"}[feature]
                values[feature] = columns[1].selectbox(label, sorted(data[feature].unique()))
            submitted = st.form_submit_button("Estimate churn probability")
        if submitted:
            probability = model.predict_proba(pd.DataFrame([values]))[0, 1]
            st.metric("Estimated churn probability", f"{probability:.1%}")
            st.caption("This educational estimate reflects patterns in the historical dataset. Scenario inputs remain in the session.")

    with methodology:
        st.header("Holdout evaluation")
        st.write(f"The evaluation uses {holdout_size:,} records from a stratified 20% holdout.")
        for label, value in metrics.items():
            st.metric(label, f"{value:.3f}")
        st.write("The model learns numeric scaling and categorical encoding from training records, then fits logistic regression. Customer identifiers are excluded.")


if __name__ == "__main__":
    main()
