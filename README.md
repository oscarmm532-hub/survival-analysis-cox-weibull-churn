# Survival Analysis & Right-Censored Churn Modeling (Cox PH & Weibull AFT)

A statistical time-to-event modeling engine built with **Python**, **NumPy**, **SciPy**, **Pandas**, **Matplotlib**, and **Streamlit** that analyzes right-censored customer churn cohorts using **Kaplan-Meier** curves with Greenwood 95% confidence intervals, **Weibull AFT** censored maximum likelihood estimation, **Cox Proportional Hazards**, and **Harrell's Concordance Index (C-index)**.

🚀 **Live Demo:** [Try the Survival Analysis & Churn Console Here](https://oscar-survival-churn.streamlit.app/)

## Modular Survival Analysis Architecture
```mermaid
flowchart LR
    A["Right-Censored SaaS Cohort<br/>Observed Time & Event Indicator"] --> B["Kaplan-Meier Estimator<br/>Non-Parametric S(t) & Greenwood CI"]
    B --> C["Weibull AFT (MLE)<br/>Parametric Scale & Shape k"]
    C --> D["Cox Proportional Hazards<br/>Partial Likelihood & Breslow H₀(t)"]
    D --> E["Out-of-Sample Evaluation<br/>Harrell's C-Index & Hazard Ratios"]
```

## Project Structure
* `src/survival_data.py` — Generates synthetic SaaS retention cohorts with Weibull event times and administrative/random right-censoring driven by billing plan, support tickets, feature adoption, and monthly spend.
* `src/survival_models.py` — Implements **Kaplan-Meier** with 95% Greenwood confidence intervals, **Weibull AFT** via censored MLE (`scipy.optimize.minimize`), **Cox PH** via Breslow partial likelihood, **Harrell's C-index**, and hazard ratio extraction.
* `app.py` — Interactive Streamlit workstation with sliders for cohort size, right-censoring rate, and individual customer profiles, rendering Kaplan-Meier curves by billing plan, Cox vs. Weibull survival trajectories, hazard ratio forest bars, and retention probabilities at 12 and 24 months.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Right-Censoring Awareness:** Properly handles active, non-churned accounts at the end of the observation window instead of dropping or biasing them as zero-tenure records.
* **Parametric vs. Semi-Parametric Benchmarking:** Compares closed-form **Weibull AFT** hazard trajectories against flexible **Cox PH** Breslow baseline estimates on out-of-sample test splits using **Harrell's C-index**.
* **Interpretable Churn Drivers:** Translates Cox coefficients directly into multiplicative **Hazard Ratios ($\exp(\beta)$)** to quantify exact risk increases or reductions per covariate.

<img width="920" height="388" alt="image" src="https://github.com/user-attachments/assets/7f799009-b99b-4b9b-884b-f2a9e7c94aa6" />
