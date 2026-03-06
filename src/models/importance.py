"""
Feature importance analysis and pruning.

Methods
-------
- SHAP-style gain importance from LGB/XGB
- Permutation importance (model-agnostic)
- Consensus ranking across models
- Returns pruned feature list with configurable top-N or threshold
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss


def get_tree_importance(
    models: dict,
    feature_cols: list[str],
    importance_type: str = "gain",
) -> pd.DataFrame:
    """
    Extract gain-based feature importance from LGB and XGB models.
    Returns a DataFrame with columns: feature, lgb_gain, xgb_gain, consensus_rank
    """
    rows = {}
    for name, model in models.items():
        if isinstance(model, lgb.LGBMClassifier):
            imp = model.feature_importances_
            rows[f"{name}_gain"] = dict(zip(feature_cols, imp))
        elif isinstance(model, xgb.XGBClassifier):
            scores = model.get_booster().get_score(importance_type=importance_type)
            # XGB may skip zero-importance features
            imp = [scores.get(f, 0.0) for f in feature_cols]
            rows[f"{name}_gain"] = dict(zip(feature_cols, imp))

    df = pd.DataFrame(rows, index=feature_cols).fillna(0)

    # Normalise each model's scores to [0,1]
    for col in df.columns:
        mx = df[col].max()
        if mx > 0:
            df[col] = df[col] / mx

    df["mean_gain"] = df.mean(axis=1)
    df = df.sort_values("mean_gain", ascending=False).reset_index()
    df.rename(columns={"index": "feature"}, inplace=True)

    # Consensus rank
    df["rank"] = range(1, len(df) + 1)
    return df


def get_permutation_importance(
    model,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_cols: list[str],
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Model-agnostic permutation importance on a held-out set."""
    result = permutation_importance(
        model, X_val.fillna(-999), y_val,
        n_repeats=n_repeats,
        scoring="neg_log_loss",
        random_state=42,
        n_jobs=-1,
    )
    df = pd.DataFrame({
        "feature": feature_cols,
        "perm_importance_mean": result.importances_mean,
        "perm_importance_std":  result.importances_std,
    }).sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)
    return df


def prune_features(
    importance_df: pd.DataFrame,
    top_n: int | None = None,
    min_gain: float = 0.01,
) -> list[str]:
    """
    Return pruned feature list.
    If top_n is set, take the top N by mean_gain.
    Otherwise, take all features above min_gain threshold.
    """
    df = importance_df[importance_df["mean_gain"] >= min_gain]
    if top_n:
        df = df.head(top_n)
    return df["feature"].tolist()


def run_importance_analysis(
    train_df: pd.DataFrame,
    models: dict,
    feature_cols: list[str],
    val_season: int | None = None,
    top_n: int = 80,
    save_path: str = "submissions/feature_importance.csv",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Full importance analysis: tree importance + optional permutation.
    Returns (importance_df, pruned_feature_cols).
    """
    print("Computing tree-based importance ...")
    imp_df = get_tree_importance(models, feature_cols)

    # Permutation importance on last held-out season
    if val_season is not None:
        print(f"Computing permutation importance on season {val_season} ...")
        val = train_df[train_df["Season"] == val_season]
        X_v = val[feature_cols].fillna(-999)
        y_v = val["Target"]
        # Use XGB (usually strongest)
        xgb_model = models.get("xgb")
        if xgb_model and len(y_v) > 0:
            perm = get_permutation_importance(xgb_model, X_v, y_v, feature_cols)
            imp_df = imp_df.merge(
                perm[["feature", "perm_importance_mean"]],
                on="feature", how="left"
            )

    imp_df.to_csv(save_path, index=False)
    print(f"Importance saved -> {save_path}")

    pruned = prune_features(imp_df, top_n=top_n)
    print(f"Features: {len(feature_cols)} -> {len(pruned)} after pruning (top {top_n})")
    return imp_df, pruned
