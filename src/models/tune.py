"""
XGBoost hyperparameter tuning with Optuna.
Uses temporal CV (leave-one-season-out) as the objective.

Usage
-----
from src.models.tune import tune_xgb
best_params = tune_xgb(train_df, feature_cols, n_trials=100)
"""
import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from pathlib import Path
from sklearn.metrics import log_loss

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _cv_logloss(params: dict, df: pd.DataFrame, feature_cols: list[str],
                min_train_seasons: int = 8) -> float:
    """One pass of temporal CV for a given param set. Returns mean log-loss."""
    seasons = sorted(df["Season"].unique())
    losses = []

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

        model = xgb.XGBClassifier(
            **params,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
            random_state=42,
            use_label_encoder=False,
        )
        model.fit(X_tr, y_tr)
        preds = np.clip(model.predict_proba(X_v)[:, 1], 1e-7, 1 - 1e-7)
        losses.append(log_loss(y_v, preds))

    return float(np.mean(losses)) if losses else 1.0


def tune_xgb(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_trials: int = 80,
    save_path: str = "submissions/best_xgb_params.json",
) -> dict:
    """
    Run Optuna study and return best XGBoost hyperparameters.
    Saves params to save_path.
    """
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 300, 1500),
            "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 7),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 20),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.4, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
        }
        return _cv_logloss(params, df, feature_cols)

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    print(f"\nBest log-loss: {study.best_value:.5f}")
    print(f"Best params:   {best}")

    Path(save_path).parent.mkdir(exist_ok=True)
    Path(save_path).write_text(json.dumps(best, indent=2))
    print(f"Params saved -> {save_path}")

    return best


def tune_lgb(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_trials: int = 80,
    save_path: str = "submissions/best_lgb_params.json",
) -> dict:
    """Run Optuna study for LightGBM. Returns best params."""
    import lightgbm as lgb

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 300, 1500),
            "learning_rate":   trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "num_leaves":      trial.suggest_int("num_leaves", 16, 127),
            "max_depth":       trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "objective":       "binary",
            "verbose":         -1,
        }
        seasons = sorted(df["Season"].unique())
        losses = []
        for i, val_season in enumerate(seasons):
            if i < 8:
                continue
            train = df[df["Season"] < val_season]
            val   = df[df["Season"] == val_season]
            X_tr = train[feature_cols].fillna(-999)
            y_tr = train["Target"]
            X_v  = val[feature_cols].fillna(-999)
            y_v  = val["Target"]
            if len(y_v) == 0 or y_v.nunique() < 2:
                continue
            model = lgb.LGBMClassifier(**params, n_jobs=-1, random_state=42)
            model.fit(X_tr, y_tr)
            preds = np.clip(model.predict_proba(X_v)[:, 1], 1e-7, 1 - 1e-7)
            losses.append(log_loss(y_v, preds))
        return float(np.mean(losses)) if losses else 1.0

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = study.best_params
    print(f"\nBest LGB log-loss: {study.best_value:.5f}")
    Path(save_path).parent.mkdir(exist_ok=True)
    Path(save_path).write_text(json.dumps(best, indent=2))
    return best
