import numpy as np
import pandas as pd
from scipy.optimize import minimize

FEATURE_COLS = ["annual_plan", "support_tickets", "feature_adoption", "monthly_spend_k"]


def fit_kaplan_meier(times: np.ndarray, events: np.ndarray) -> pd.DataFrame:
  """Estimador no paramétrico de Kaplan-Meier con intervalos de confianza de Greenwood (95%)."""
  order = np.argsort(times)
  t_sorted = times[order]
  e_sorted = events[order]

  unique_event_times = np.unique(t_sorted[e_sorted == 1])
  rows = [{"time": 0.0, "survival": 1.0, "ci_low": 1.0, "ci_high": 1.0, "at_risk": len(times)}]

  s_curr = 1.0
  greenwood_sum = 0.0

  for t in unique_event_times:
    at_risk = int(np.sum(t_sorted >= t))
    d_i = int(np.sum((t_sorted == t) & (e_sorted == 1)))
    if at_risk <= 0:
      continue

    s_curr *= 1.0 - (d_i / at_risk)
    if at_risk > d_i:
      greenwood_sum += d_i / (at_risk * (at_risk - d_i))

    se = s_curr * np.sqrt(greenwood_sum)
    rows.append({
        "time": float(t),
        "survival": float(s_curr),
        "ci_low": float(np.clip(s_curr - 1.96 * se, 0.0, 1.0)),
        "ci_high": float(np.clip(s_curr + 1.96 * se, 0.0, 1.0)),
        "at_risk": at_risk,
    })

  return pd.DataFrame(rows)


def compute_concordance_index(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
  """Calcula el Concordance Index (C-index) de Harrell (mayor riesgo => menor tiempo)."""
  concordant = 0.0
  permissible = 0.0
  n = len(times)

  # Muestreo determinista ligero si n es grande para mantener respuesta rápida en UI
  step = 1 if n <= 600 else 2
  idx_list = range(0, n, step)
  for i in idx_list:
    if events[i] != 1:
      continue
    t_i = times[i]
    r_i = risk_scores[i]
    later_mask = times > t_i
    if not np.any(later_mask):
      continue
    r_j = risk_scores[later_mask]
    permissible += len(r_j)
    concordant += np.sum(r_i > r_j) + 0.5 * np.sum(r_i == r_j)

  return float(concordant / max(1.0, permissible))


class WeibullAFTModel:
  """Regresión paramétrica Weibull AFT ajustada por Máxima Verosimilitud censurada."""

  def __init__(self):
    self.intercept_: float = 0.0
    self.beta_: np.ndarray = np.zeros(len(FEATURE_COLS))
    self.shape_k_: float = 1.0

  def fit(self, X: np.ndarray, t: np.ndarray, e: np.ndarray) -> "WeibullAFTModel":
    t_safe = np.maximum(t, 1e-4)
    p = X.shape[1]

    def neg_log_lik(params: np.ndarray) -> float:
      b0 = params[0]
      beta = params[1 : 1 + p]
      log_k = np.clip(params[-1], -2.0, 2.5)
      k = np.exp(log_k)

      eta = np.clip(b0 + (X @ beta), -6.0, 8.0)
      lam = np.exp(eta)
      z = np.clip(t_safe / lam, 1e-6, 1e4)

      log_h = np.log(k) - eta + (k - 1.0) * np.log(z)
      cum_h = z**k
      ll = np.sum(e * log_h - cum_h)
      reg = 1e-3 * np.sum(beta**2)
      return float(-ll + reg)

    init = np.zeros(p + 2)
    init[0] = float(np.log(np.median(t_safe)))
    res = minimize(neg_log_lik, init, method="BFGS")
    self.intercept_ = float(res.x[0])
    self.beta_ = res.x[1 : 1 + p].copy()
    self.shape_k_ = float(np.exp(np.clip(res.x[-1], -2.0, 2.5)))
    return self

  def predict_survival(self, X_row: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    eta = float(self.intercept_ + (X_row @ self.beta_))
    lam = np.exp(eta)
    return np.exp(-((np.maximum(t_grid, 0.0) / lam) ** self.shape_k_))

  def predict_risk(self, X: np.ndarray) -> np.ndarray:
    # Menor escala de tiempo implica mayor riesgo de churn
    return -(self.intercept_ + (X @ self.beta_))


class CoxPHModel:
  """Modelo semiparamétrico de Riesgos Proporcionales de Cox (verosimilitud parcial de Breslow)."""

  def __init__(self):
    self.beta_: np.ndarray = np.zeros(len(FEATURE_COLS))
    self.baseline_times_: np.ndarray = np.array([0.0])
    self.baseline_cum_haz_: np.ndarray = np.array([0.0])
    self.x_mean_: np.ndarray = np.zeros(len(FEATURE_COLS))

  def fit(self, X: np.ndarray, t: np.ndarray, e: np.ndarray) -> "CoxPHModel":
    # Centrar covariables mejora estabilidad numérica
    self.x_mean_ = np.mean(X, axis=0)
    Xc = X - self.x_mean_

    order = np.argsort(t)
    t_s = t[order]
    e_s = e[order]
    X_s = Xc[order]

    def neg_partial_ll(beta: np.ndarray) -> float:
      lin = np.clip(X_s @ beta, -15.0, 15.0)
      exp_lin = np.exp(lin)
      # Suma acumulada inversa de exp(X*beta) para el conjunto en riesgo R(t_i)
      risk_sum = np.cumsum(exp_lin[::-1])[::-1]
      event_mask = e_s == 1
      ll = np.sum(lin[event_mask] - np.log(np.maximum(risk_sum[event_mask], 1e-12)))
      reg = 1e-3 * np.sum(beta**2)
      return float(-ll + reg)

    res = minimize(neg_partial_ll, np.zeros(X.shape[1]), method="BFGS")
    self.beta_ = res.x.copy()

    # Riesgo acumulado base de Breslow H0(t)
    exp_lin = np.exp(np.clip(X_s @ self.beta_, -15.0, 15.0))
    risk_sum = np.cumsum(exp_lin[::-1])[::-1]
    event_times = np.unique(t_s[e_s == 1])
    b_times = [0.0]
    b_haz = [0.0]
    h_acc = 0.0
    for et in event_times:
      mask_t = t_s == et
      d_t = float(np.sum(e_s[mask_t]))
      denom = float(risk_sum[mask_t][0])
      h_acc += d_t / max(1e-12, denom)
      b_times.append(float(et))
      b_haz.append(h_acc)

    self.baseline_times_ = np.array(b_times)
    self.baseline_cum_haz_ = np.array(b_haz)
    return self

  def predict_survival(self, X_row: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    rel_risk = float(np.exp(np.clip((X_row - self.x_mean_) @ self.beta_, -15.0, 15.0)))
    h0_interp = np.interp(t_grid, self.baseline_times_, self.baseline_cum_haz_)
    return np.exp(-h0_interp * rel_risk)

  def predict_risk(self, X: np.ndarray) -> np.ndarray:
    return (X - self.x_mean_) @ self.beta_

  def hazard_ratios_df(self, feature_names: list[str]) -> pd.DataFrame:
    hr = np.exp(self.beta_)
    return pd.DataFrame({
        "feature": feature_names,
        "cox_coef": np.round(self.beta_, 4),
        "hazard_ratio": np.round(hr, 3),
        "effect_pct": np.round((hr - 1.0) * 100.0, 1),
    })


def run_survival_benchmark(df: pd.DataFrame) -> dict:
  """Ajusta Kaplan-Meier, Weibull AFT y Cox PH y evalúa C-index out-of-sample."""
  X = df[FEATURE_COLS].to_numpy(dtype=float)
  t = df["time_months"].to_numpy(dtype=float)
  e = df["event"].to_numpy(dtype=int)

  # Split train / test 75% / 25%
  split_idx = int(len(df) * 0.75)
  X_tr, X_te = X[:split_idx], X[split_idx:]
  t_tr, t_te = t[:split_idx], t[split_idx:]
  e_tr, e_te = e[:split_idx], e[split_idx:]

  weibull = WeibullAFTModel().fit(X_tr, t_tr, e_tr)
  cox = CoxPHModel().fit(X_tr, t_tr, e_tr)

  c_index_weibull = compute_concordance_index(t_te, e_te, weibull.predict_risk(X_te))
  c_index_cox = compute_concordance_index(t_te, e_te, cox.predict_risk(X_te))

  km_monthly = fit_kaplan_meier(t[df["annual_plan"].to_numpy() == 0], e[df["annual_plan"].to_numpy() == 0])
  km_annual = fit_kaplan_meier(t[df["annual_plan"].to_numpy() == 1], e[df["annual_plan"].to_numpy() == 1])

  return {
      "weibull": weibull,
      "cox": cox,
      "c_index_weibull": round(c_index_weibull, 4),
      "c_index_cox": round(c_index_cox, 4),
      "km_monthly": km_monthly,
      "km_annual": km_annual,
      "hr_df": cox.hazard_ratios_df(FEATURE_COLS),
      "censoring_pct": round((1.0 - float(np.mean(e))) * 100.0, 1),
  }
