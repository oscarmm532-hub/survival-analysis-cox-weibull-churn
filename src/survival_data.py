import numpy as np
import pandas as pd


def generate_survival_churn_cohort(
    n_customers: int = 1200,
    max_horizon_months: float = 36.0,
    censor_rate_target: float = 0.35,
    seed: int = 42,
) -> pd.DataFrame:
  """Genera una cohorte SaaS con tiempos de churn Weibull y censura por la derecha."""
  rng = np.random.default_rng(seed)

  # Covariables realistas de negocio
  annual_plan = rng.binomial(1, 0.42, size=n_customers)
  support_tickets = rng.poisson(2.2, size=n_customers).astype(float)
  feature_adoption = np.clip(rng.normal(0.58, 0.20, size=n_customers), 0.05, 1.0)
  monthly_spend_k = np.clip(rng.lognormal(mean=-0.3, sigma=0.55, size=n_customers), 0.15, 5.0)

  # Efecto verdadero sobre el log-tiempo de supervivencia (AFT Weibull)
  # Positivo => mayor tiempo retenido (menor riesgo de churn)
  true_beta_aft = np.array([0.55, -0.18, 1.15, 0.22])
  true_intercept = 2.15
  true_shape_k = 1.45  # k > 1 => riesgo creciente con el tiempo (wear-out)

  X_mat = np.column_stack([annual_plan, support_tickets, feature_adoption, monthly_spend_k])
  log_scale = true_intercept + (X_mat @ true_beta_aft)
  scale_lambda = np.exp(log_scale)

  # Muestreo de tiempos de evento reales desde distribución Weibull
  u = rng.uniform(1e-6, 1.0 - 1e-6, size=n_customers)
  true_event_time = scale_lambda * ((-np.log(u)) ** (1.0 / true_shape_k))

  # Censura administrativa + abandono de observación aleatorio por la derecha
  censor_scale = np.quantile(true_event_time, max(0.25, 1.0 - censor_rate_target)) * 1.15
  random_censor_time = rng.uniform(4.0, max(6.0, censor_scale), size=n_customers)
  censor_time = np.minimum(max_horizon_months, random_censor_time)

  observed_time = np.minimum(true_event_time, censor_time)
  observed_time = np.clip(observed_time, 0.25, max_horizon_months)
  event_observed = (true_event_time <= censor_time).astype(int)

  return pd.DataFrame({
      "customer_id": [f"CUST-{i+1:04d}" for i in range(n_customers)],
      "time_months": np.round(observed_time, 2),
      "event": event_observed,
      "annual_plan": annual_plan,
      "support_tickets": support_tickets,
      "feature_adoption": np.round(feature_adoption, 3),
      "monthly_spend_k": np.round(monthly_spend_k, 3),
  })
