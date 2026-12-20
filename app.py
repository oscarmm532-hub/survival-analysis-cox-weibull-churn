import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from survival_data import generate_survival_churn_cohort
from survival_models import run_survival_benchmark

st.set_page_config(
    page_title="Survival Analysis: Cox PH & Weibull AFT",
    page_icon="⏱️",
    layout="wide",
)

st.title("⏱️ Survival Analysis & Right-Censored Churn Modeling (Cox PH & Weibull AFT)")
st.markdown(
    "Statistical time-to-event engine built with **Python**, **NumPy**, **SciPy**, **Pandas**,"
    " **Matplotlib**, and **Streamlit** featuring **Kaplan-Meier** curves with Greenwood 95% CIs,"
    " **Weibull AFT** censored MLE, **Cox Proportional Hazards**, and **Harrell's C-index**."
)

with st.sidebar:
  st.header("Cohort & Customer Profile")
  n_customers = st.slider("Cohort Size (Customers)", 500, 2000, 1200, 100)
  censor_target = st.slider("Right-Censoring Rate (%)", 15, 60, 35, 5) / 100.0
  st.divider()
  st.subheader("Inspect Individual Customer")
  prof_annual = st.selectbox("Billing Plan", options=[("Monthly Plan", 0), ("Annual Plan", 1)], format_func=lambda x: x[0])[1]
  prof_tickets = st.slider("Support Tickets (per quarter)", 0.0, 8.0, 2.0, 1.0)
  prof_adopt = st.slider("Feature Adoption Score", 0.05, 1.0, 0.60, 0.05)
  prof_spend = st.slider("Monthly Spend ($k)", 0.2, 3.5, 0.9, 0.1)

df_cohort = generate_survival_churn_cohort(
    n_customers=n_customers,
    max_horizon_months=36.0,
    censor_rate_target=censor_target,
    seed=42,
)
res = run_survival_benchmark(df_cohort)

t_grid = np.linspace(0.0, 36.0, 120)
x_prof = np.array([float(prof_annual), float(prof_tickets), float(prof_adopt), float(prof_spend)])
s_cox_prof = res["cox"].predict_survival(x_prof, t_grid)
s_weib_prof = res["weibull"].predict_survival(x_prof, t_grid)

ret_12m = float(np.interp(12.0, t_grid, s_cox_prof) * 100.0)
ret_24m = float(np.interp(24.0, t_grid, s_cox_prof) * 100.0)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Cox PH C-Index (Test)", f"{res['c_index_cox']:.4f}")
m2.metric(
    "Weibull AFT C-Index (Test)",
    f"{res['c_index_weibull']:.4f}",
    delta=f"Shape k = {res['weibull'].shape_k_:.2f}",
)
m3.metric("Observed Right-Censoring", f"{res['censoring_pct']:.1f}%")
m4.metric("Profile Retention (12m / 24m)", f"{ret_12m:.1f}% / {ret_24m:.1f}%")

col_km, col_ind = st.columns([1.05, 1.05])

with col_km:
  st.subheader("1. Kaplan-Meier Survival Curves by Billing Plan")
  km_m = res["km_monthly"]
  km_a = res["km_annual"]
  fig1, ax1 = plt.subplots(figsize=(6.4, 4.2), dpi=150)
  ax1.step(km_m["time"], km_m["survival"], where="post", color="#dc2626", linewidth=2.2, label="Monthly Plan")
  ax1.fill_between(km_m["time"], km_m["ci_low"], km_m["ci_high"], step="post", color="#dc2626", alpha=0.14)
  ax1.step(km_a["time"], km_a["survival"], where="post", color="#2563eb", linewidth=2.2, label="Annual Plan")
  ax1.fill_between(km_a["time"], km_a["ci_low"], km_a["ci_high"], step="post", color="#2563eb", alpha=0.14)
  ax1.set_xlabel("Tenure (Months)")
  ax1.set_ylabel("Survival Probability S(t)")
  ax1.set_ylim(0.0, 1.03)
  ax1.set_title("Non-Parametric Retention (95% Greenwood CI)", fontsize=10.4, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.5, loc="lower left")
  plt.tight_layout()
  st.pyplot(fig1)

with col_ind:
  st.subheader("2. Predicted Customer Survival: Cox PH vs. Weibull AFT")
  fig2, ax2 = plt.subplots(figsize=(6.4, 4.2), dpi=150)
  ax2.plot(t_grid, s_cox_prof, color="#10b981", linewidth=2.4, label="Cox PH (Breslow Baseline)")
  ax2.plot(t_grid, s_weib_prof, color="#7c3aed", linestyle="--", linewidth=2.3, label="Weibull AFT (Parametric MLE)")
  ax2.axhline(0.5, color="#111827", linestyle=":", linewidth=1.2, label="Median Survival (50%)")
  ax2.set_xlabel("Horizon (Months)")
  ax2.set_ylabel("Retention Probability S(t | X)")
  ax2.set_ylim(0.0, 1.03)
  ax2.set_title("Individual Customer Retention Trajectory", fontsize=10.4, fontweight="bold")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.4, loc="lower left")
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

col_hr, col_tbl = st.columns([1.0, 1.1])

with col_hr:
  st.subheader("3. Cox Proportional Hazards Ratios (exp(β))")
  hr_df = res["hr_df"]
  fig3, ax3 = plt.subplots(figsize=(6.2, 3.4), dpi=150)
  y_pos = np.arange(len(hr_df))
  colors = ["#dc2626" if h > 1.0 else "#10b981" for h in hr_df["hazard_ratio"]]
  ax3.barh(y_pos, hr_df["hazard_ratio"], color=colors, edgecolor="#111827", linewidth=0.7)
  ax3.axvline(1.0, color="#111827", linestyle="--", linewidth=1.4, label="Neutral Risk (HR = 1.0)")
  ax3.set_yticks(y_pos)
  ax3.set_yticklabels(hr_df["feature"], fontsize=9.0)
  ax3.invert_yaxis()
  ax3.set_xlabel("Hazard Ratio (HR > 1 Increases Churn Risk)")
  ax3.grid(axis="x", linestyle="--", alpha=0.35)
  ax3.legend(fontsize=8.3)
  plt.tight_layout()
  st.pyplot(fig3)

with col_tbl:
  st.subheader("4. Hazard Ratio Estimates & Cohort Sample")
  st.dataframe(hr_df, use_container_width=True, hide_index=True)
  st.dataframe(df_cohort.head(5), use_container_width=True, hide_index=True)
