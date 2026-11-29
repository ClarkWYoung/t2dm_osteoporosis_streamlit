"""
Interpretable Machine Learning Web Calculator for Osteoporosis Risk Stratification
in Patients with Type 2 Diabetes Mellitus (T2DM).

Model: 7-Variable Logistic Regression (Sex, Age, BMI, P, ALB, HGB, LHR)
Interpretability: Exact Probability-Scale Shapley Additive Explanations (SHAP)
"""

from __future__ import annotations

import json
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="T2DM Osteoporosis Risk Calculator",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1B365D 0%, #274C77 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 12px rgba(27, 54, 93, 0.14);
    }
    .main-header h1 {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
        line-height: 1.3;
    }
    .main-header p {
        font-size: 0.92rem;
        margin: 0;
        color: #E2E8F0;
    }
    .badge-row {
        margin-top: 0.7rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .risk-card-high {
        background: #FEF2F2;
        border-left: 5px solid #DC2626;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .risk-card-low {
        background: #F0FDF4;
        border-left: 5px solid #0D9488;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    .risk-title {
        font-size: 1.12rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .metric-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    .disclaimer-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.84rem;
        color: #78350F;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model & Exact Shapley Engine (Deterministic, Zero Raw Data Required)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts() -> dict:
    artifact_path = Path(__file__).parent / "model_artifacts.json"
    with open(artifact_path, "r", encoding="utf-8") as f:
        return json.load(f)


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def predict_probability(x: np.ndarray, intercept: float, betas: np.ndarray) -> tuple[float, float]:
    log_odds = float(intercept + np.dot(x, betas))
    prob = float(sigmoid(log_odds))
    return prob, log_odds


def compute_exact_shap(
    x: np.ndarray,
    bg_centroids: np.ndarray,
    bg_weights: np.ndarray,
    intercept: float,
    betas: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """
    Compute exact interventional probability-scale Shapley values for M=7 predictors.
    Mathematically equivalent to shap.KernelExplainer with exhaustive 2^7 = 128 coalitions.
    """
    m = len(betas)
    bg_contrib = bg_centroids * betas[None, :]  # (K, M)
    x_contrib = x * betas  # (M,)

    masks = np.arange(1 << m, dtype=np.uint32)[:, None]  # (128, 1)
    bits = ((masks >> np.arange(m, dtype=np.uint32)) & 1).astype(float)  # (128, M)

    x_part = bits @ x_contrib  # (128,)
    bg_part = (1.0 - bits) @ bg_contrib.T  # (128, K)
    lp = intercept + x_part[:, None] + bg_part  # (128, K)
    f_vals = sigmoid(lp) @ bg_weights  # (128,)

    fact = np.array([factorial(k) for k in range(m + 1)], dtype=float)
    s_counts = bits.sum(axis=1).astype(int)
    shap_vals = np.zeros(m, dtype=float)
    all_masks = np.arange(1 << m)

    for i in range(m):
        bit_i = 1 << i
        idx_without = np.where((all_masks & bit_i) == 0)[0]
        idx_with = idx_without | bit_i
        s = s_counts[idx_without]
        w = fact[s] * fact[m - s - 1] / fact[m]
        shap_vals[i] = float(np.sum(w * (f_vals[idx_with] - f_vals[idx_without])))

    return float(f_vals[0]), float(f_vals[-1]), shap_vals


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------
def make_gauge_chart(prob: float, threshold: float) -> go.Figure:
    prob_pct = prob * 100.0
    thr_pct = threshold * 100.0
    bar_color = "#DC2626" if prob >= threshold else "#0D9488"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38, "color": "#1E293B"}},
            title={"text": "Predicted Osteoporosis Probability", "font": {"size": 15, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, thr_pct], "color": "#CCFBF1"},
                    {"range": [thr_pct, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#1B365D", "width": 3},
                    "thickness": 0.85,
                    "value": thr_pct,
                },
            },
        )
    )
    fig.add_annotation(
        x=0.5,
        y=-0.06,
        text=f"Clinical Decision Cutoff: {thr_pct:.0f}%",
        showarrow=False,
        font={"size": 12, "color": "#475569"},
    )
    fig.update_layout(height=275, margin=dict(l=20, r=20, t=45, b=20), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def make_shap_waterfall_chart(
    feature_labels: list[str],
    shap_vals: np.ndarray,
    base_val: float,
    pred_val: float,
) -> go.Figure:
    order = np.argsort(np.abs(shap_vals))[::-1]
    ordered_labels = [feature_labels[i] for i in order]
    ordered_vals = [float(shap_vals[i] * 100.0) for i in order]

    x_labels = ["Baseline Risk"] + ordered_labels + ["Predicted Risk"]
    measures = ["absolute"] + ["relative"] * len(ordered_labels) + ["total"]
    y_vals = [base_val * 100.0] + ordered_vals + [0.0]
    text_labels = (
        [f"{base_val * 100:.1f}%"]
        + [f"{v:+.1f}%" for v in ordered_vals]
        + [f"{pred_val * 100:.1f}%"]
    )

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=text_labels,
            textposition="outside",
            connector={"line": {"color": "#94A3B8", "width": 1, "dash": "dot"}},
            increasing={"marker": {"color": "#E11D48"}},
            decreasing={"marker": {"color": "#0284C7"}},
            totals={"marker": {"color": "#1B365D"}},
        )
    )
    y_max = max(100.0, max(pred_val, base_val) * 100.0 + 15.0)
    fig.update_layout(
        title="Individualized SHAP Waterfall Plot (Probability Contribution in Percentage Points)",
        yaxis_title="Osteoporosis Probability (%)",
        yaxis=dict(range=[0, min(115.0, y_max)], gridcolor="#E2E8F0"),
        xaxis=dict(tickangle=-20),
        height=390,
        margin=dict(l=45, r=20, t=55, b=75),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
    )
    return fig


def make_shap_bar_chart(feature_labels: list[str], shap_vals: np.ndarray) -> go.Figure:
    order = np.argsort(np.abs(shap_vals))
    labels = [feature_labels[i] for i in order]
    vals = [float(shap_vals[i] * 100.0) for i in order]
    colors = ["#E11D48" if v > 0 else "#0284C7" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in vals],
            textposition="outside",
        )
    )
    max_abs = max(5.0, max(abs(v) for v in vals) * 1.28)
    fig.update_layout(
        title="Feature-Level Impact Direction (Red = Risk-Increasing, Blue = Risk-Reducing)",
        xaxis_title="SHAP Impact on Probability (%)",
        xaxis=dict(range=[-max_abs, max_abs], zeroline=True, zerolinecolor="#334155", gridcolor="#E2E8F0"),
        height=340,
        margin=dict(l=20, r=30, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    return fig


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
artifacts = load_artifacts()
FEATURES = artifacts["features"]
INTERCEPT = float(artifacts["intercept"])
BETAS = np.array([artifacts["coefficients"][f] for f in FEATURES], dtype=float)
BG_CENTROIDS = np.array(artifacts["shap_background"]["centroids"], dtype=float)
BG_WEIGHTS = np.array(artifacts["shap_background"]["weights"], dtype=float)
DEFAULT_THRESHOLD = float(artifacts["default_threshold"])
REF_STATS = artifacts["reference_stats"]

# Preset clinical cases
PRESETS = {
    "Cohort Median Profile": {
        "sex": "Male", "age": 63, "bmi": 19.87, "p": 1.23, "alb": 40.1, "hgb": 132.0, "lc": 1.85, "hdl": 1.16, "lhr": 1.58
    },
    "Low-Risk Case (Figure 4C)": {
        "sex": "Male", "age": 62, "bmi": 22.91, "p": 1.26, "alb": 37.0, "hgb": 129.0, "lc": 1.87, "hdl": 1.22, "lhr": 1.53
    },
    "High-Risk Elderly Female": {
        "sex": "Female", "age": 76, "bmi": 17.80, "p": 1.05, "alb": 35.0, "hgb": 108.0, "lc": 1.18, "hdl": 1.24, "lhr": 0.95
    },
}

if "inputs" not in st.session_state:
    st.session_state["inputs"] = PRESETS["Cohort Median Profile"].copy()


def apply_preset(name: str) -> None:
    st.session_state["inputs"] = PRESETS[name].copy()


# Header Banner
st.markdown(
    """
    <div class="main-header">
        <h1>Osteoporosis Risk Stratification Tool for Patients with Type 2 Diabetes Mellitus</h1>
        <p>An Interpretable Machine Learning Clinical Decision Aid Derived from Routinely Available Demographic and Laboratory Parameters</p>
        <div class="badge-row">
            <span class="badge">7-Variable Logistic Regression</span>
            <span class="badge">Internal Validation AUC: 0.88 (95% CI: 0.85–0.90)</span>
            <span class="badge">External NHANES AUC: 0.76 (95% CI: 0.74–0.77)</span>
            <span class="badge">Exact SHAP Interpretability</span>
            <span class="badge">TRIPOD+AI Compliant</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: Clinical Inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Patient Clinical Parameters")

    st.caption("Quick Demo Presets (for rapid evaluation):")
    p_cols = st.columns(3)
    if p_cols[0].button("Median", use_container_width=True):
        apply_preset("Cohort Median Profile")
        st.rerun()
    if p_cols[1].button("Low Risk", use_container_width=True):
        apply_preset("Low-Risk Case (Figure 4C)")
        st.rerun()
    if p_cols[2].button("High Risk", use_container_width=True):
        apply_preset("High-Risk Elderly Female")
        st.rerun()

    st.divider()
    cur = st.session_state["inputs"]

    # 1. Sex
    sex_label = st.radio(
        "Sex",
        options=["Male", "Female"],
        index=0 if cur["sex"] == "Male" else 1,
        horizontal=True,
    )
    sex_val = 1.0 if sex_label == "Male" else 2.0

    # 2. Age
    age_val = float(
        st.number_input(
            "Age (years)",
            min_value=18,
            max_value=105,
            value=int(cur["age"]),
            step=1,
            help=f"Development cohort median: {REF_STATS['Age']['median']} [IQR: {REF_STATS['Age']['p25']}–{REF_STATS['Age']['p75']}]",
        )
    )

    # 3. BMI (direct or auto-computed)
    bmi_mode = st.radio(
        "BMI Input Mode",
        options=["Direct BMI (kg/m²)", "Calculate from Height & Weight"],
        horizontal=True,
    )
    if bmi_mode == "Direct BMI (kg/m²)":
        bmi_val = float(
            st.number_input(
                "Body Mass Index — BMI (kg/m²)",
                min_value=12.0,
                max_value=55.0,
                value=float(cur["bmi"]),
                step=0.1,
                format="%.2f",
                help=f"Development cohort median: {REF_STATS['BMI']['median']} kg/m²",
            )
        )
    else:
        c_hw1, c_hw2 = st.columns(2)
        height_cm = c_hw1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=165.0, step=0.5)
        weight_kg = c_hw2.number_input("Weight (kg)", min_value=30.0, max_value=180.0, value=54.0, step=0.5)
        bmi_val = float(weight_kg / ((height_cm / 100.0) ** 2))
        st.info(f"Calculated BMI: **{bmi_val:.2f} kg/m²**")

    st.divider()
    st.subheader("Routine Laboratory Indicators")

    # 4. Phosphorus
    p_val = float(
        st.number_input(
            "Serum Phosphorus — P (mmol/L)",
            min_value=0.20,
            max_value=3.00,
            value=float(cur["p"]),
            step=0.01,
            format="%.2f",
            help="Typical adult reference: 0.85–1.51 mmol/L. To convert from mg/dL: multiply by 0.3229.",
        )
    )

    # 5. Albumin
    alb_val = float(
        st.number_input(
            "Serum Albumin — ALB (g/L)",
            min_value=15.0,
            max_value=65.0,
            value=float(cur["alb"]),
            step=0.5,
            format="%.1f",
            help="Typical adult reference: 35–55 g/L. To convert from g/dL: multiply by 10.",
        )
    )

    # 6. Hemoglobin
    hgb_val = float(
        st.number_input(
            "Hemoglobin — HGB (g/L)",
            min_value=40.0,
            max_value=210.0,
            value=float(cur["hgb"]),
            step=1.0,
            format="%.1f",
            help="Typical adult reference: 115–175 g/L. To convert from g/dL: multiply by 10.",
        )
    )

    # 7. LHR (auto-compute from LC / HDL-C or direct)
    lhr_mode = st.radio(
        "LHR Input Mode",
        options=["Auto-calculate (LC / HDL-C)", "Direct LHR Entry"],
        horizontal=True,
    )
    if lhr_mode == "Auto-calculate (LC / HDL-C)":
        c_lh1, c_lh2 = st.columns(2)
        lc_val = c_lh1.number_input(
            "Lymphocyte Count (×10⁹/L)",
            min_value=0.10,
            max_value=15.00,
            value=float(cur["lc"]),
            step=0.05,
            format="%.2f",
        )
        hdl_val = c_lh2.number_input(
            "HDL-C (mmol/L)",
            min_value=0.20,
            max_value=4.00,
            value=float(cur["hdl"]),
            step=0.02,
            format="%.2f",
            help="To convert HDL-C from mg/dL to mmol/L: multiply by 0.02586.",
        )
        lhr_val = float(lc_val / hdl_val)
        st.info(f"Calculated LHR: **{lhr_val:.2f}**")
    else:
        lhr_val = float(
            st.number_input(
                "Lymphocyte-to-HDL-C Ratio (LHR)",
                min_value=0.05,
                max_value=15.00,
                value=float(cur["lhr"]),
                step=0.05,
                format="%.2f",
                help="LHR = Lymphocyte count (×10⁹/L) / HDL-C (mmol/L)",
            )
        )

    st.divider()
    with st.expander("⚙️ Clinical Setting & Threshold Options"):
        threshold = st.slider(
            "High-Risk Probability Threshold",
            min_value=0.05,
            max_value=0.80,
            value=DEFAULT_THRESHOLD,
            step=0.01,
            help=(
                "Default = 0.37 (locked hospital validation threshold achieving sensitivity ≥ 0.70 "
                "and specificity = 0.87). Lower thresholds (e.g., 0.15–0.25) may be considered "
                "for lower-prevalence community screening after local recalibration."
            ),
        )

    with st.expander("🔄 Conventional (US) to SI Unit Converter"):
        st.caption("Quick conversion reference for U.S. laboratory units:")
        st.markdown(
            "- **Phosphorus:** `mg/dL × 0.3229 = mmol/L`\n"
            "- **Albumin:** `g/dL × 10 = g/L`\n"
            "- **Hemoglobin:** `g/dL × 10 = g/L`\n"
            "- **HDL-C:** `mg/dL × 0.02586 = mmol/L`"
        )

# ---------------------------------------------------------------------------
# Run Inference & Exact SHAP
# ---------------------------------------------------------------------------
x_input = np.array([sex_val, age_val, bmi_val, p_val, alb_val, hgb_val, lhr_val], dtype=float)
prob, log_odds = predict_probability(x_input, INTERCEPT, BETAS)
base_val, shap_pred, shap_vals = compute_exact_shap(x_input, BG_CENTROIDS, BG_WEIGHTS, INTERCEPT, BETAS)

is_high_risk = prob >= threshold
feature_display = [
    f"Sex ({sex_label})",
    f"Age ({age_val:.0f} y)",
    f"BMI ({bmi_val:.2f})",
    f"P ({p_val:.2f})",
    f"ALB ({alb_val:.1f})",
    f"HGB ({hgb_val:.0f})",
    f"LHR ({lhr_val:.2f})",
]

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Individual Risk & SHAP Explanation",
        "📈 Model Formula & Validation Metrics",
        "📂 Batch CSV Prediction",
        "ℹ️ About & Citation",
    ]
)

with tab1:
    col_left, col_right = st.columns([1.05, 1.35], gap="large")

    with col_left:
        st.plotly_chart(make_gauge_chart(prob, threshold), use_container_width=True)

        if is_high_risk:
            st.markdown(
                f"""
                <div class="risk-card-high">
                    <div class="risk-title" style="color:#B91C1C;">⚠️ High Osteoporosis Risk ({prob*100:.1f}%)</div>
                    <div style="font-size:0.9rem;color:#7F1D1D;">
                        Predicted probability exceeds the clinical cutoff (<b>{threshold*100:.0f}%</b>).
                        <b>Prioritized dual-energy X-ray absorptiometry (DXA)</b> evaluation and comprehensive
                        bone health assessment are recommended.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-card-low">
                    <div class="risk-title" style="color:#0F766E;">✅ Low Osteoporosis Risk ({prob*100:.1f}%)</div>
                    <div style="font-size:0.9rem;color:#134E4A;">
                        Predicted probability is below the clinical cutoff (<b>{threshold*100:.0f}%</b>).
                        Continue routine T2DM management, bone-healthy lifestyle counseling, and periodic reassessment
                        as clinically indicated.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Risk", f"{prob*100:.1f}%")
        m2.metric("Baseline Risk", f"{base_val*100:.1f}%")
        m3.metric("Linear Predictor (Logit)", f"{log_odds:+.3f}")

        # Out-of-range advisory
        warnings = []
        if bmi_val > 40.94 or bmi_val < 15.06:
            warnings.append(f"BMI ({bmi_val:.2f}) lies outside the derivation cohort range (15.06–40.94 kg/m²).")
        if age_val < 45:
            warnings.append(f"Age ({age_val:.0f} y) is below the derivation cohort minimum (45 years).")
        if warnings:
            st.warning("**Extrapolation Notice:** " + " ".join(warnings))

    with col_right:
        st.plotly_chart(
            make_shap_waterfall_chart(feature_display, shap_vals, base_val, prob),
            use_container_width=True,
        )
        st.plotly_chart(
            make_shap_bar_chart(feature_display, shap_vals),
            use_container_width=True,
        )

    st.subheader("Detailed Predictor Attribution Table")
    rows = []
    units = ["1=Male, 2=Female", "years", "kg/m²", "mmol/L", "g/L", "g/L", "ratio"]
    for i, f in enumerate(FEATURES):
        val_str = sex_label if f == "Sex" else f"{x_input[i]:.2f}"
        rs = REF_STATS[f]
        med_str = "Male 52.5%" if f == "Sex" else f"{rs['median']:.2f} [{rs['p25']:.2f}–{rs['p75']:.2f}]"
        c_info = artifacts["coef_table"][i]
        rows.append(
            {
                "Predictor": f,
                "Patient Input": val_str,
                "Unit": units[i],
                "Cohort Median [IQR]": med_str,
                "Odds Ratio (95% CI)": f"{c_info['or']:.3f} ({c_info['or_ci_low']:.3f}–{c_info['or_ci_high']:.3f})",
                "SHAP Impact (ΔProb)": f"{shap_vals[i]*100:+.2f}%",
                "Direction": "↑ Increases Risk" if shap_vals[i] > 0 else "↓ Reduces Risk",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="disclaimer-box">
            <b>Clinical Disclaimer:</b> This calculator is intended solely as a preliminary risk-stratification aid
            to support targeted DXA screening referrals in adults with T2DM. It is not a diagnostic substitute for
            DXA bone mineral density testing or individualized clinical judgment. Local calibration and threshold
            adjustment are recommended prior to deployment in community healthcare settings.
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab2:
    st.subheader("Final 7-Variable Logistic Regression Equation")
    eq_str = (
        f"logit(P) = {INTERCEPT:.4f} "
        f"+ {BETAS[0]:.4f} × Sex "
        f"+ {BETAS[1]:.4f} × Age "
        f"− {abs(BETAS[2]):.4f} × BMI "
        f"− {abs(BETAS[3]):.4f} × P "
        f"− {abs(BETAS[4]):.4f} × ALB "
        f"− {abs(BETAS[5]):.4f} × HGB "
        f"− {abs(BETAS[6]):.4f} × LHR"
    )
    st.code(eq_str + "\nPredicted Probability P = 1 / (1 + exp(-logit(P)))", language="text")
    st.caption("Coding: Sex = 1 for Male, 2 for Female; Age in years; BMI in kg/m²; P in mmol/L; ALB in g/L; HGB in g/L; LHR = LC (×10⁹/L) / HDL-C (mmol/L).")

    st.subheader("Regression Coefficients and Odds Ratios (Training Cohort, n = 1,142)")
    coef_df = pd.DataFrame(artifacts["coef_table"]).rename(
        columns={
            "feature": "Predictor",
            "coef": "Beta (β)",
            "se": "Std. Error",
            "or": "Odds Ratio (OR)",
            "or_ci_low": "OR 95% CI Low",
            "or_ci_high": "OR 95% CI High",
            "p_value": "P value",
        }
    )
    coef_df["P value"] = coef_df["P value"].apply(lambda p: "<0.001" if p < 0.001 else f"{p:.4f}")
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

    st.subheader("Internal & External Validation Summary")
    iv = artifacts["internal_validation_metrics"]
    ev = artifacts["external_validation_metrics"]
    perf_df = pd.DataFrame(
        [
            {
                "Validation Cohort": f"Internal Validation (First Affiliated Hospital of Sun Yat-sen Univ., n = {iv['n']})",
                "AUC (95% CI)": f"{iv['auc']:.3f} ({iv['auc_ci']})",
                "Brier Score": f"{iv['brier']:.3f}",
                "Accuracy": f"{iv['accuracy']:.2f}",
                "Sensitivity": f"{iv['sensitivity']:.2f}",
                "Specificity": f"{iv['specificity']:.2f}",
                "Threshold": f"{DEFAULT_THRESHOLD:.2f}",
            },
            {
                "Validation Cohort": f"External Validation ({ev['cohort']}, n = {ev['n']:,})",
                "AUC (95% CI)": f"{ev['auc']:.3f} ({ev['auc_ci']})",
                "Brier Score": f"{ev['brier']:.3f}",
                "Accuracy": f"{ev['accuracy']:.2f}",
                "Sensitivity": f"{ev['sensitivity']:.2f}",
                "Specificity": f"{ev['specificity']:.2f}",
                "Threshold": f"{DEFAULT_THRESHOLD:.2f} (locked)",
            },
        ]
    )
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Batch Osteoporosis Risk Prediction (CSV Upload)")
    st.write(
        "Upload a CSV file containing the seven required columns: `Sex`, `Age`, `BMI`, `P`, `ALB`, `HGB`, and `LHR` "
        "(or provide `LC` and `HDL_C` instead of `LHR` for automatic calculation). "
        "`Sex` may be coded as `1`/`2` or `Male`/`Female`."
    )

    sample_template = pd.DataFrame(
        [
            {"Sex": 1, "Age": 62, "BMI": 22.91, "P": 1.26, "ALB": 37.0, "HGB": 129.0, "LHR": 1.53},
            {"Sex": 2, "Age": 76, "BMI": 17.80, "P": 1.05, "ALB": 35.0, "HGB": 108.0, "LHR": 0.95},
        ]
    )
    st.download_button(
        "⬇️ Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="t2dm_osteoporosis_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Patient CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
            df_work = df_in.copy()

            # Auto-calculate LHR if LC & HDL_C supplied
            if "LHR" not in df_work.columns and {"LC", "HDL_C"}.issubset(df_work.columns):
                df_work["LHR"] = df_work["LC"].astype(float) / df_work["HDL_C"].astype(float)

            # Map string Sex values if provided
            if "Sex" in df_work.columns and df_work["Sex"].dtype == object:
                sex_map = {"male": 1, "m": 1, "1": 1, "female": 2, "f": 2, "2": 2}
                df_work["Sex"] = df_work["Sex"].astype(str).str.strip().str.lower().map(sex_map)

            missing_cols = [c for c in FEATURES if c not in df_work.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                X_batch = df_work[FEATURES].astype(float).values
                logits_b = INTERCEPT + X_batch @ BETAS
                probs_b = sigmoid(logits_b)
                df_out = df_in.copy()
                df_out["Predicted_Risk_Prob"] = np.round(probs_b, 4)
                df_out["Predicted_Risk_Pct"] = np.round(probs_b * 100.0, 2)
                df_out["Risk_Category"] = np.where(probs_b >= threshold, "High Risk", "Low Risk")

                st.success(f"Successfully computed predictions for **{len(df_out)}** patients (threshold = {threshold:.2f}).")
                st.dataframe(df_out.head(50), use_container_width=True)
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="t2dm_osteoporosis_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Error processing file: {exc}")

with tab4:
    st.subheader("Study Overview & Privacy Assurance")
    st.markdown(
        """
        - **Study Design:** Retrospective multi-cohort prediction-model development and external validation study adhering to the **TRIPOD+AI** reporting guidelines.
        - **Development Cohort:** 1,631 hospitalized patients with T2DM from the First Affiliated Hospital of Sun Yat-sen University (2024–2025; 70% training, 30% internal validation).
        - **External Validation Cohort:** 3,738 adults with T2DM from five U.S. NHANES cycles (2005–2020).
        - **Feature Selection:** Consensus intersection of univariable logistic regression, 10-fold cross-validated LASSO regression, and the Boruta algorithm across 43 candidate indicators.
        - **Data Privacy:** No individual patient records are stored in this application or transmitted to external servers. All predictions and exact Shapley explanations are computed on the fly using published regression coefficients and anonymized summary centroids.
        """
    )
    st.subheader("Suggested Citation")
    st.info(
        "Development and External Validation of an Interpretable Machine Learning Model for Predicting "
        "Osteoporosis Risk in Patients with Type 2 Diabetes Mellitus. (Manuscript under review)."
    )
