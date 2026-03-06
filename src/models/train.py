"""
Model training with temporal cross-validation.

Models
------
  - LightGBM
  - XGBoost
  - Calibrated Logistic Regression
  - Ensemble (weighted average)

Metric : log-loss (Kaggle scoring)
CV     : leave-one-season-out (train on seasons 1..T-1, validate on T)
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model  import LogisticRegression
from sklearn.calibration   import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import log_loss
from sklearn.pipeline      import Pipeline
import lightgbm as lgb
import xgboost  as xgb
from pathlib import Path


# ── Feature selection ────────────────────────────────────────────────────────

def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return model input columns (difference + raw numeric, no leakage)."""
    exclude = {"Season", "TeamA", "TeamB", "Target", "ID",
               "SeedA", "SeedB", "SeedA_norm", "SeedB_norm",
               "A_SeedRegion", "B_SeedRegion"}
    # Prefer difference features + priority singles
    diff_cols    = [c for c in df.columns if c.startswith("D_")]
    seed_cols    = [c for c in df.columns if "Seed" in c and c not in exclude
                    and c not in diff_cols]
    massey_cols  = [c for c in df.columns if ("Massey" in c or "Rank_" in c)
                    and c not in diff_cols]
    other_cols   = [c for c in df.columns
                    if c not in exclude
                    and not c.startswith(("A_", "B_"))
                    and c not in diff_cols + seed_cols + massey_cols]
    # Deduplicate while preserving order
    seen = set()
    result = []
    for c in diff_cols + seed_cols + massey_cols + other_cols:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


# ── Base model definitions ───────────────────────────────────────────────────

def _lgb_model():
    return lgb.LGBMClassifier(
        n_estimators=800,
        learning_rate=0.02,
        num_leaves=31,
        max_depth=5,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="binary",
        metric="binary_logloss",
        verbose=-1,
        n_jobs=-1,
        random_state=42,
    )


def _xgb_model():
    return xgb.XGBClassifier(
        n_estimators=800,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="logloss",
        use_label_encoder=False,
        verbosity=0,
        n_jobs=-1,
        random_state=42,
    )


def _lr_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", CalibratedClassifierCV(
            LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs"),
            cv=5, method="isotonic"
        )),
    ])


# ── Temporal CV ──────────────────────────────────────────────────────────────

def temporal_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    min_train_seasons: int = 5,
    verbose: bool = True,
) -> dict:
    """
    Leave-one-season-out CV over all available seasons.
    Returns per-season and aggregate log-loss.
    """
    seasons = sorted(df["Season"].unique())
    results = []

    for i, val_season in enumerate(seasons):
        if i < min_train_seasons:
            continue

        train = df[df["Season"] < val_season]
        val   = df[df["Season"] == val_season]

        X_tr = train[feature_cols].fillna(-999)
        y_tr = train["Target"]
        X_v  = val[feature_cols].fillna(-999)
        y_v  = val["Target"]

        if len(y_v) == 0 or y_v.nunique() < 2:
            continue

        preds = {}
        for name, model in [("lgb", _lgb_model()), ("xgb", _xgb_model()), ("lr", _lr_model())]:
            model.fit(X_tr, y_tr)
            preds[name] = model.predict_proba(X_v)[:, 1]

        # Simple average ensemble
        preds["ensemble"] = np.mean(list(preds.values()), axis=0)
        preds["ensemble"] = np.clip(preds["ensemble"], 0.05, 0.95)

        row = {"Season": val_season, "n_games": len(y_v)}
        for name, p in preds.items():
            row[f"logloss_{name}"] = log_loss(y_v, np.clip(p, 1e-7, 1 - 1e-7))
        results.append(row)

        if verbose:
            print(
                f"  Season {val_season:4d} (n={len(y_v):3d})  "
                f"LGB={row['logloss_lgb']:.4f}  "
                f"XGB={row['logloss_xgb']:.4f}  "
                f"LR={row['logloss_lr']:.4f}  "
                f"Ensemble={row['logloss_ensemble']:.4f}"
            )

    results_df = pd.DataFrame(results)
    if verbose and len(results_df):
        print("\nMean log-loss across seasons:")
        for col in [c for c in results_df.columns if c.startswith("logloss_")]:
            print(f"  {col:25s}: {results_df[col].mean():.4f}")

    return results_df


# ── Full training (all data) ─────────────────────────────────────────────────

def train_final_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    ensemble_weights: dict | None = None,
    xgb_params: dict | None = None,
    lgb_params: dict | None = None,
) -> dict:
    """
    Train final models on ALL available labelled data.
    Accepts optional tuned hyperparameter dicts from Optuna.
    Returns dict of fitted models.
    """
    X = df[feature_cols].fillna(-999)
    y = df["Target"]

    lgb_m = _lgb_model()
    xgb_m = _xgb_model()

    if lgb_params:
        safe = {k: v for k, v in lgb_params.items()
                if k not in ("objective", "verbose", "metric")}
        lgb_m.set_params(**safe)
    if xgb_params:
        safe = {k: v for k, v in xgb_params.items()
                if k not in ("eval_metric", "verbosity",
                             "use_label_encoder", "n_jobs")}
        xgb_m.set_params(**safe)

    models = {"lgb": lgb_m, "xgb": xgb_m, "lr": _lr_model()}
    for name, m in models.items():
        print(f"  Training {name} on {len(y)} samples ...")
        m.fit(X, y)

    return models


def predict_ensemble(
    models: dict,
    X: pd.DataFrame,
    weights: dict | None = None,
) -> np.ndarray:
    """Weighted ensemble prediction."""
    if weights is None:
        weights = {k: 1.0 for k in models}

    total = sum(weights.values())
    pred  = np.zeros(len(X))
    for name, m in models.items():
        w = weights.get(name, 1.0) / total
        pred += w * m.predict_proba(X.fillna(-999))[:, 1]

    return np.clip(pred, 0.05, 0.95)
