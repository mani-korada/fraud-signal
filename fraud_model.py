"""Leakage-aware fraud model for PaySim-compatible data.

Only transaction fields known before authorization are read. Data, scoring and
explanations are for demonstration; do not deploy as a financial decision gate.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
BASE_COLUMNS = ("step", "type", "amount", "oldbalanceOrg", "oldbalanceDest")
FEATURE_NAMES = ("Log amount", "Origin balance (log)", "Destination balance (log)",
                 "Amount vs. origin balance", "Hour of day (sin)", "Hour of day (cos)") + TYPES
FEATURE_COLS = [f"f{i}" for i in range(len(FEATURE_NAMES))]
SOURCE_DEMO = "Synthetic, PaySim-format demo (not the official dataset)"
SOURCE_PAYSIM = "User-provided PaySim CSV"
MIN_DRIFT_ROWS = 60
DRIFT_PSI_THRESHOLD = 0.25
DRIFT_TYPE_THRESHOLD = 0.15


def make_demo(rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Generate repeatable overlapping patterns, not actual transactions."""
    if rows < 200:
        raise ValueError("At least 200 demo rows are required")
    rng = np.random.default_rng(seed)
    step = 1 + np.arange(rows) // max(4, rows // 240)
    types = rng.choice(TYPES, rows, p=[.21, .35, .04, .27, .13])
    amount = rng.lognormal(9, 1.32, rows)
    old_org = rng.lognormal(10.2, 1.9, rows)
    old_dest = rng.lognormal(11.1, 2.1, rows)
    old_dest[rng.random(rows) < .18] = 0
    # Draw labels stochastically from overlapping patterns. Labels are generated
    # in code for this demo (including intentional irreducible uncertainty).
    relevant_type = np.isin(types, ["CASH_OUT", "TRANSFER"])
    log_risk = (-6.15 + 1.55 * relevant_type +
                1.00 * (types == "TRANSFER") +
                1.5 * (amount > 3 * (old_org + 1)) +
                1.1 * (amount > 45000) + .55 * (old_dest == 0) +
                .28 * (step > int(step[-1] * .78)))
    probability = 1 / (1 + np.exp(-log_risk))
    fraud = (rng.random(rows) < probability).astype(int)
    return pd.DataFrame(dict(step=step, type=types, amount=amount.round(2),
                             oldbalanceOrg=old_org.round(2),
                             oldbalanceDest=old_dest.round(2), isFraud=fraud))


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(BASE_COLUMNS[:3]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing transaction fields: {', '.join(sorted(missing))}")
    out = pd.DataFrame(index=df.index)
    for col in ("step", "amount", "oldbalanceOrg", "oldbalanceDest"):
        series = pd.to_numeric(df[col], errors="coerce") if col in df else 0.0
        val = np.asarray(series, dtype=float)
        if np.any(~np.isfinite(val)) or np.any(val < 0) or np.any(val > 1e15):
            raise ValueError(f"{col} must be finite and between 0 and 1e15")
        if col == "step" and np.any(np.floor(val) != val):
            raise ValueError("step must be an integer")
        out[col] = series
    out["type"] = df["type"].astype(str).str.strip().str.upper().str.replace("-", "_", regex=False)
    if not out["type"].isin(TYPES).all():
        raise ValueError(f"type must be one of {', '.join(TYPES)}")
    return out


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = _normalize(df)
    log_a = np.log1p(d["amount"])
    log_b = np.log1p(d["oldbalanceOrg"])
    hour = (d["step"] - 1) % 24
    cols = [log_a, log_b, np.log1p(d["oldbalanceDest"]),
            (log_a - log_b).clip(-15, 15), np.sin(hour / 24 * 2 * np.pi),
            np.cos(hour / 24 * 2 * np.pi)]
    cols.extend((d["type"] == key).astype(float) for key in TYPES)
    return pd.DataFrame(np.column_stack(cols), columns=FEATURE_COLS, index=df.index)


@dataclass
class ModelBundle:
    xgb: XGBClassifier
    lgb: LGBMClassifier
    isolation: IsolationForest
    calibrator: LogisticRegression
    reference: pd.DataFrame
    threshold: float
    report: dict
    version: str

    def _raw(self, x: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.xgb.predict(x, output_margin=True),
                                self.lgb.predict(x, raw_score=True),
                                -self.isolation.decision_function(x)])

    def _probabilities(self, x: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(self._raw(x))[:, 1]

    def score(self, transaction: Mapping, *, explain: bool = True) -> dict:
        x = feature_frame(pd.DataFrame([dict(transaction)]))
        raw = self._raw(x)
        risk = float(self.calibrator.predict_proba(raw)[0, 1])
        verdict = risk >= self.threshold
        result = dict(risk_score=risk, flagged=bool(verdict),
                      anomaly_score=float(raw[0, 2]), threshold=self.threshold,
                      model_version=self.version)
        if not explain:
            return result
        from xgboost import DMatrix
        # Both APIs emit TreeSHAP contributions in raw-margin space. Multiplying
        # by the calibrator coefficients yields additive log-odds explanations.
        xphi = self.xgb.get_booster().predict(DMatrix(x), pred_contribs=True)[0]
        lphi = self.lgb.booster_.predict(x, pred_contrib=True)[0]
        coef = self.calibrator.coef_[0]
        tree = xphi * coef[0] + lphi * coef[1]
        base = float(tree[-1] + self.calibrator.intercept_[0])
        contributions = [(name, float(v)) for name, v in zip(FEATURE_NAMES, tree[:-1])]
        contributions.append(("Isolation Forest anomaly signal", float(raw[0, 2] * coef[2])))
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        result.update(contributions=[{"feature": name, "effect": score}
                                     for name, score in contributions],
                      explanation_baseline=base,
                      log_odds=float(self.calibrator.decision_function(raw)[0]),
                      explanation_units="additive log-odds; model associations, not causes")
        return result


def _segments(d: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    d = d.sort_values("step", kind="stable").reset_index(drop=True)
    ticks = d.step.unique()
    if len(ticks) < 12:
        raise ValueError("At least 12 unique time steps are required for chronological splits")
    a, b, c = [ticks[int(len(ticks) * q)] for q in (.58, .73, .86)]
    parts = (d[d.step < a], d[(d.step >= a) & (d.step < b)],
             d[(d.step >= b) & (d.step < c)], d[d.step >= c])
    if any(len(p) < 20 or p.isFraud.nunique() != 2 for p in parts):
        raise ValueError("Need at least 20 rows and both labels in each chronological split")
    return parts


def train_frame(df: pd.DataFrame, source: str = SOURCE_DEMO, seed: int = 42,
                version: str = "v1") -> ModelBundle:
    """Train on past only; separate calibration, tuning and holdout time blocks."""
    normalized = _normalize(df)
    if "isFraud" not in df:
        raise ValueError("Expected isFraud confirmed labels")
    labels = pd.to_numeric(df["isFraud"], errors="coerce")
    if not labels.isin((0, 1)).all():
        raise ValueError("isFraud must contain only confirmed binary labels (0 or 1)")
    normalized["isFraud"] = labels.astype(int)
    fit, cal, tuning, test = _segments(normalized)
    n_pos = int(fit.isFraud.sum())
    ratio = (len(fit) - n_pos) / n_pos
    x_fit = feature_frame(fit)
    xgb = XGBClassifier(n_estimators=110, max_depth=4, learning_rate=.09,
                        subsample=.88, colsample_bytree=.9, n_jobs=2,
                        scale_pos_weight=ratio, random_state=seed, tree_method="hist",
                        eval_metric="logloss")
    lgb = LGBMClassifier(n_estimators=120, num_leaves=21, max_depth=6,
                         learning_rate=.065, min_child_samples=28, n_jobs=2,
                         scale_pos_weight=ratio, random_state=seed, verbosity=-1)
    anomaly = IsolationForest(n_estimators=100, max_samples=256, n_jobs=2,
                              random_state=seed, contamination="auto")
    xgb.fit(x_fit, fit.isFraud)
    lgb.fit(x_fit, fit.isFraud)
    anomaly.fit(x_fit.loc[fit.isFraud == 0])
    cal_model = LogisticRegression(max_iter=1000, random_state=seed)
    bundle = ModelBundle(xgb, lgb, anomaly, cal_model, fit[list(BASE_COLUMNS)].copy(),
                         .5, {}, version)
    cal_model.fit(bundle._raw(feature_frame(cal)), cal.isFraud)
    tuning_risk = bundle._probabilities(feature_frame(tuning))
    precision, recall, thresholds = precision_recall_curve(tuning.isFraud, tuning_risk)
    f2 = 5 * precision[:-1] * recall[:-1] / np.maximum(4 * precision[:-1] + recall[:-1], 1e-8)
    bundle.threshold = float(thresholds[int(np.argmax(f2))])
    test_x = feature_frame(test)
    test_risk = bundle._probabilities(test_x)
    flagged = test_risk >= bundle.threshold
    p, r, f1, _ = precision_recall_fscore_support(test.isFraud, flagged, average="binary", zero_division=0)
    bundle.report = dict(
        data_source=source, version=version, rows=len(normalized),
        test_rows=len(test), fraud_test_rows=int(test.isFraud.sum()),
        average_precision=float(average_precision_score(test.isFraud, test_risk)),
        roc_auc=float(roc_auc_score(test.isFraud, test_risk)),
        brier=float(brier_score_loss(test.isFraud, test_risk)),
        precision=float(p), recall=float(r), f1=float(f1), threshold=bundle.threshold,
        training_positive_weight=float(ratio),
        models=["XGBoost", "LightGBM", "Isolation Forest", "Logistic calibration"],
        split=[dict(role=role, rows=len(d), start=int(d.step.min()), end=int(d.step.max()),
                    positives=int(d.isFraud.sum()))
               for role, d in zip(("fit", "calibration", "threshold", "holdout"),
                                  (fit, cal, tuning, test))],
        caveat="Metrics reflect temporal holdout on the named dataset only; not real-world evidence.",
    )
    return bundle


def train(csv_path: Optional[str] = None, rows: int = 12000, seed: int = 42,
          version: str = "v1") -> ModelBundle:
    if csv_path:
        df = pd.read_csv(Path(csv_path), usecols=lambda col: col in (*BASE_COLUMNS, "isFraud"))
        return train_frame(df, SOURCE_PAYSIM, seed, version)
    return train_frame(make_demo(rows, seed), SOURCE_DEMO, seed, version)


def drift(bundle: ModelBundle, transactions: list[dict]) -> dict:
    """Compare unlabeled feature distributions with training only; not accuracy."""
    n = len(transactions)
    if n < MIN_DRIFT_ROWS:
        return dict(status="insufficient_data", sample_size=n, min_samples=MIN_DRIFT_ROWS,
                    drift_detected=False, features={})
    current = _normalize(pd.DataFrame(transactions))
    ref = bundle.reference
    values = {}
    for key in ("amount", "oldbalanceOrg", "oldbalanceDest"):
        cut = np.unique(np.quantile(ref[key], [.1,.2,.3,.4,.5,.6,.7,.8,.9]))
        edges = np.r_[-np.inf, cut, np.inf]
        p = np.histogram(ref[key], bins=edges)[0].astype(float) + .5
        q = np.histogram(current[key], bins=edges)[0].astype(float) + .5
        p /= p.sum()
        q /= q.sum()
        value = float(np.sum((q - p) * np.log(q / p)))
        values[key] = dict(metric="PSI", value=value, threshold=DRIFT_PSI_THRESHOLD,
                           shifted=bool(value >= DRIFT_PSI_THRESHOLD))
    freq = ref.type.value_counts(normalize=True).reindex(TYPES, fill_value=0)
    now = current.type.value_counts(normalize=True).reindex(TYPES, fill_value=0)
    distance = float(.5 * (freq - now).abs().sum())
    values["type"] = dict(metric="total_variation", value=distance,
                          threshold=DRIFT_TYPE_THRESHOLD, shifted=bool(distance >= DRIFT_TYPE_THRESHOLD))
    flagged = any(value["shifted"] for value in values.values())
    return dict(status="shift_detected" if flagged else "stable",
                sample_size=n, min_samples=MIN_DRIFT_ROWS, drift_detected=flagged, features=values,
                meaning="A distribution shift is an alert, not evidence of invalid decisions.")

