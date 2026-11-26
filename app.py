"""Interactive Streamlit web application for the Ecommerce Customers Linear Regression model."""

from pathlib import Path
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "Avg. Session Length",
    "Time on App",
    "Time on Website",
    "Length of Membership",
]
TARGET = "Yearly Amount Spent"
DATA_PATH = Path(__file__).resolve().parent / "Ecommerce Customers"


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    """Load the Ecommerce Customers CSV dataset."""
    return pd.read_csv(path)


@st.cache_resource
def train_model(df: pd.DataFrame, test_size: float, random_state: int) -> dict:
    """Split the dataset, train LinearRegression, and compute evaluation metrics."""
    x = df[FEATURES]
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    residuals = y_test - predictions

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    coef_df = pd.DataFrame(
        {"Feature": FEATURES, "Coefficient": model.coef_}
    ).sort_values("Coefficient", ascending=False)

    return {
        "model": model,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "residuals": residuals,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "coef_df": coef_df,
    }


def build_feature_inputs(df: pd.DataFrame) -> dict[str, float]:
    """Render sidebar/column controls for customer feature inputs and return values."""
    preset_options = ["Custom (Dataset Mean)"] + [
        f"Customer #{i} ({df.loc[i, 'Email']})" for i in range(10)
    ]
    selected_preset = st.selectbox("Load sample customer or enter custom values", preset_options)

    if selected_preset == "Custom (Dataset Mean)":
        defaults = {feat: float(df[feat].mean()) for feat in FEATURES}
    else:
        idx = int(selected_preset.split("#")[1].split(" ")[0])
        defaults = {feat: float(df.loc[idx, feat]) for feat in FEATURES}

    inputs: dict[str, float] = {}
    col1, col2 = st.columns(2)
    for i, feat in enumerate(FEATURES):
        col = col1 if i % 2 == 0 else col2
        min_val = float(math.floor(df[feat].min() * 0.8))
        max_val = float(math.ceil(df[feat].max() * 1.2))
        with col:
            inputs[feat] = st.slider(
                label=feat,
                min_value=min_val,
                max_value=max_val,
                value=round(defaults[feat], 2),
                step=0.05,
            )

    if selected_preset != "Custom (Dataset Mean)":
        idx = int(selected_preset.split("#")[1].split(" ")[0])
        st.caption(
            f"Actual recorded {TARGET} for Customer #{idx}: "
            f"**${df.loc[idx, TARGET]:,.2f}**"
        )

    return inputs


def render_prediction_tab(df: pd.DataFrame, artifacts: dict) -> None:
    """Render the interactive spend predictor and contribution breakdown."""
    st.subheader("Predict Yearly Amount Spent")
    st.write(
        "Adjust the customer engagement metrics below to estimate their yearly spending "
        "using the trained Multiple Linear Regression model."
    )

    user_inputs = build_feature_inputs(df)
    input_df = pd.DataFrame([user_inputs])
    model: LinearRegression = artifacts["model"]
    predicted_spend = float(model.predict(input_df)[0])
    dataset_mean = float(df[TARGET].mean())
    delta_from_mean = predicted_spend - dataset_mean

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Yearly Spend", f"${predicted_spend:,.2f}")
    m2.metric("Dataset Average Spend", f"${dataset_mean:,.2f}")
    m3.metric("Difference vs. Average", f"${delta_from_mean:+,.2f}")

    contributions = [
        {"Component": "Intercept (Baseline)", "Amount ($)": float(model.intercept_)}
    ]
    for feat, coef in zip(FEATURES, model.coef_):
        contributions.append(
            {"Component": feat, "Amount ($)": float(coef * user_inputs[feat])}
        )
    contrib_df = pd.DataFrame(contributions)

    fig = px.bar(
        contrib_df,
        x="Amount ($)",
        y="Component",
        orientation="h",
        title="Prediction Breakdown by Model Component",
        text_auto=".2f",
        color="Amount ($)",
        color_continuous_scale="Blues",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    st.plotly_chart(fig, width="stretch")


def render_model_tab(artifacts: dict) -> None:
    """Render model equation, coefficients, and performance metrics."""
    st.subheader("Model Performance & Coefficients")
    model: LinearRegression = artifacts["model"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² Score", f"{artifacts['r2']:.4f}")
    c2.metric("MAE", f"${artifacts['mae']:.2f}")
    c3.metric("MSE", f"{artifacts['mse']:.2f}")
    c4.metric("RMSE", f"${artifacts['rmse']:.2f}")

    terms = [
        f"({coef:.4f} × {feat})" for feat, coef in zip(FEATURES, model.coef_)
    ]
    equation = f"Yearly Amount Spent = {model.intercept_:.4f} + " + " + ".join(terms)
    st.markdown("**Learned Linear Equation:**")
    st.code(equation, language="text")

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        st.markdown("**Feature Coefficients**")
        st.dataframe(
            artifacts["coef_df"].style.format({"Coefficient": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )
    with col_right:
        fig = px.bar(
            artifacts["coef_df"],
            x="Coefficient",
            y="Feature",
            orientation="h",
            title="Impact per +1 Unit Increase ($ Spent / Year)",
            text_auto=".2f",
            color="Coefficient",
            color_continuous_scale="Teal",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, width="stretch")

    st.info(
        "Holding other features constant, **Length of Membership** has the largest impact "
        "per unit (~$61.7/year), followed by **Time on App** (~$38.6/min) and "
        "**Avg. Session Length** (~$25.7/min), while **Time on Website** has minimal linear effect."
    )


def render_evaluation_tab(artifacts: dict) -> None:
    """Render actual-vs-predicted and residual diagnostic plots."""
    st.subheader("Model Evaluation & Residual Diagnostics")
    y_test = artifacts["y_test"]
    preds = artifacts["predictions"]
    residuals = artifacts["residuals"]

    eval_df = pd.DataFrame(
        {"Actual": y_test.values, "Predicted": preds, "Residual": residuals.values}
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_scatter = px.scatter(
            eval_df,
            x="Predicted",
            y="Actual",
            opacity=0.65,
            title="Actual vs. Predicted Yearly Amount Spent",
        )
        min_v = float(min(eval_df["Actual"].min(), eval_df["Predicted"].min()))
        max_v = float(max(eval_df["Actual"].max(), eval_df["Predicted"].max()))
        fig_scatter.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line={"color": "red", "dash": "dash"},
            )
        )
        st.plotly_chart(fig_scatter, width="stretch")

    with col2:
        fig_hist = px.histogram(
            eval_df,
            x="Residual",
            nbins=25,
            marginal="box",
            title="Distribution of Residuals (Actual - Predicted)",
        )
        st.plotly_chart(fig_hist, width="stretch")

    (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    fig_qq = go.Figure()
    fig_qq.add_trace(
        go.Scatter(x=osm, y=osr, mode="markers", name="Residuals", opacity=0.7)
    )
    fig_qq.add_trace(
        go.Scatter(
            x=osm,
            y=slope * np.array(osm) + intercept,
            mode="lines",
            name="Normal Reference",
            line={"color": "red"},
        )
    )
    fig_qq.update_layout(
        title="Normal Q-Q Plot of Residuals",
        xaxis_title="Theoretical Quantiles",
        yaxis_title="Ordered Residual Values",
    )
    st.plotly_chart(fig_qq, width="stretch")


def render_eda_tab(df: pd.DataFrame) -> None:
    """Render exploratory data analysis charts and dataset summary."""
    st.subheader("Exploratory Data Analysis")

    selected_feature = st.selectbox("Inspect relationship with Yearly Amount Spent", FEATURES)
    fig_rel = px.scatter(
        df,
        x=selected_feature,
        y=TARGET,
        opacity=0.55,
        title=f"{selected_feature} vs. {TARGET}",
    )
    slope, intercept, r_value, _, _ = stats.linregress(df[selected_feature], df[TARGET])
    x_line = np.linspace(df[selected_feature].min(), df[selected_feature].max(), 100)
    fig_rel.add_trace(
        go.Scatter(
            x=x_line,
            y=slope * x_line + intercept,
            mode="lines",
            name=f"OLS Fit (r = {r_value:.2f})",
            line={"color": "red"},
        )
    )
    st.plotly_chart(fig_rel, width="stretch")

    corr_matrix = df[FEATURES + [TARGET]].corr(numeric_only=True)
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Matrix",
    )
    st.plotly_chart(fig_corr, width="stretch")

    with st.expander("View Dataset Preview & Summary Statistics"):
        st.markdown("**First 10 Rows**")
        st.dataframe(df.head(10), width="stretch")
        st.markdown("**Descriptive Statistics**")
        st.dataframe(df.describe(), width="stretch")


def main() -> None:
    """Entrypoint for the Streamlit application."""
    st.set_page_config(
        page_title="Ecommerce Customer Spend Predictor",
        page_icon="📈",
        layout="wide",
    )

    st.title("Ecommerce Customers — Linear Regression App")
    st.caption(
        "Pure-Python web interface built on top of the Linear Regression pipeline in Project01.ipynb"
    )

    if not DATA_PATH.exists():
        st.error(f"Dataset not found at {DATA_PATH}")
        st.stop()

    df = load_dataset(DATA_PATH)

    with st.sidebar:
        st.header("Training Configuration")
        test_size = st.slider(
            "Test Split Ratio",
            min_value=0.1,
            max_value=0.5,
            value=0.3,
            step=0.05,
        )
        random_state = st.number_input(
            "Random Seed (random_state)",
            min_value=0,
            max_value=9999,
            value=42,
            step=1,
        )
        st.divider()
        st.write(f"**Rows:** {len(df)}")
        st.write(f"**Train / Test:** {int(len(df) * (1 - test_size))} / {int(len(df) * test_size)}")

    artifacts = train_model(df, test_size=test_size, random_state=int(random_state))

    tab_predict, tab_model, tab_eval, tab_eda = st.tabs(
        ["Predict Spend", "Model & Coefficients", "Evaluation & Residuals", "Data & EDA"]
    )

    with tab_predict:
        render_prediction_tab(df, artifacts)
    with tab_model:
        render_model_tab(artifacts)
    with tab_eval:
        render_evaluation_tab(artifacts)
    with tab_eda:
        render_eda_tab(df)


if __name__ == "__main__":
    main()
