import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, accuracy_score

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

st.set_page_config(layout="wide")

# ---------------- PREMIUM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f4f6fb;
}
.main-title {
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 10px;
}
.card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.05);
    margin-bottom: 15px;
}
.kpi {
    text-align: center;
    padding: 15px;
    border-radius: 12px;
    background: linear-gradient(135deg, #6C63FF, #4CAF50);
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- PDF ----------------
def generate_pdf(insight, score, cv):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    elements = []
    elements.append(Paragraph("AI Data Report", styles['Title']))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(insight, styles['Normal']))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"Score: {round(score,3)} | CV: {round(cv,3)}", styles['Normal']))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# ---------------- LOGIN ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔐 Premium Login")
    u = st.text_input("Username")
    p = st.text_input("Password", type="password")

    if st.button("Login"):
        if u == "admin" and p == "1234":
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Invalid credentials")

# ---------------- DASHBOARD ----------------
else:
    st.sidebar.title("🚀 AI SaaS Dashboard")
    st.sidebar.write("Welcome Admin 👋")
    st.sidebar.button("Logout", on_click=lambda: st.session_state.update({"logged_in": False}))

    st.markdown('<div class="main-title">📊 Smart AI Analytics Platform</div>', unsafe_allow_html=True)

    # ---------------- KPI CARDS ----------------
    k1, k2, k3, k4, k5 = st.columns(5)

    k1.markdown(f'<div class="kpi">Rows<br>{len(st.session_state.get("raw", []))}</div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi">Columns<br>{len(st.session_state.get("raw", pd.DataFrame()).columns)}</div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi">Model<br>{st.session_state.get("type", "-")}</div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi">Score<br>{round(st.session_state.get("score", 0),3)}</div>', unsafe_allow_html=True)
    k5.markdown(f'<div class="kpi">CV<br>{round(st.session_state.get("cv", 0),3)}</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📁 Data", "🤖 Model", "📊 Insights"])

    # ---------------- DATA ----------------
    with tab1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        file = st.file_uploader("Upload CSV", type=["csv"])

        if file:
            df = pd.read_csv(file)
            st.session_state["raw"] = df

        if "raw" in st.session_state:
            st.subheader("Raw Data")
            st.dataframe(st.session_state["raw"])

            if st.button("Clean Data"):
                df = st.session_state["raw"].copy()

                for col in df.columns:
                    if df[col].dtype == "object":
                        df[col].fillna(df[col].mode()[0], inplace=True)
                    else:
                        df[col].fillna(df[col].mean(), inplace=True)

                df = pd.get_dummies(df, drop_first=True)
                st.session_state["clean"] = df

        if "clean" in st.session_state:
            df = st.session_state["clean"]
            st.subheader("Clean Data")
            st.dataframe(df)

            st.subheader("Dataset Summary")
            st.write(df.describe())

            st.subheader("Correlation Heatmap")
            fig, ax = plt.subplots()
            sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
            st.pyplot(fig)

        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- MODEL ----------------
    with tab2:
        if "clean" in st.session_state:
            df = st.session_state["clean"]

            target = st.selectbox("Target Variable", df.columns)

            corr = df.corr()[target].abs().sort_values(ascending=False)
            auto_features = corr[1:6].index.tolist()

            features = st.multiselect("Features", df.columns, default=auto_features)

            if st.button("Run AutoML"):
                X = df[features]
                y = df[target]

                scaler = StandardScaler()
                X = scaler.fit_transform(X)

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                if y.nunique() < 10:
                    models = {
                        "Logistic": LogisticRegression(max_iter=1000),
                        "RF": RandomForestClassifier()
                    }
                    metric = accuracy_score
                    model_type = "Classification"
                else:
                    models = {
                        "Linear": LinearRegression(),
                        "RF": RandomForestRegressor()
                    }
                    metric = r2_score
                    model_type = "Regression"

                best_score = -999

                for name, m in models.items():
                    m.fit(X_train, y_train)
                    preds = m.predict(X_test)
                    score = metric(y_test, preds)

                    if score > best_score:
                        best_score = score
                        best_model = m
                        best_preds = preds

                cv = cross_val_score(best_model, X, y, cv=5).mean()

                st.session_state.update({
                    "model": best_model,
                    "preds": best_preds,
                    "y_test": y_test,
                    "score": best_score,
                    "cv": cv,
                    "type": model_type,
                    "features": features
                })

                st.success("Best Model Selected")

    # ---------------- INSIGHTS ----------------
    with tab3:
        if "model" in st.session_state:
            result = pd.DataFrame({
                "Actual": st.session_state["y_test"],
                "Predicted": st.session_state["preds"]
            })

            result["Error"] = result["Actual"] - result["Predicted"]

            st.subheader("Predictions")
            st.dataframe(result)

            # Scatter
            fig, ax = plt.subplots()
            ax.scatter(result["Actual"], result["Predicted"])
            st.pyplot(fig)

            # Residual
            st.subheader("Residual Plot")
            residuals = result["Error"]

            fig2, ax2 = plt.subplots()
            ax2.scatter(result["Predicted"], residuals)
            ax2.axhline(0)
            st.pyplot(fig2)

            # Forecast
            st.subheader("🔮 Forecasting")
            if st.button("Predict Next"):
                df = st.session_state["clean"]
                last = df[st.session_state["features"]].iloc[-1:]
                pred = st.session_state["model"].predict(last)
                st.success(pred)

            # AI Insights
            score = st.session_state["score"]
            cv = st.session_state["cv"]

            if cv < 0:
                insight = "Overfitting detected"
            elif cv < score:
                insight = "Model less stable"
            else:
                insight = "Model stable"

            st.info(insight)

            # PDF
            if st.button("Download PDF"):
                pdf = generate_pdf(insight, score, cv)
                st.download_button("Download", pdf, "report.pdf")