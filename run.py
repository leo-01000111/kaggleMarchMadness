"""
Main entry point.

Usage
-----
# Full pipeline (CV + submission + betting report)
python run.py

# Skip CV
python run.py --no-cv

# Run Optuna hyperparameter tuning (slow, run once)
python run.py --tune --tune-trials 100 --no-cv

# Use saved tuned params
python run.py --tuned-params submissions/best_xgb_params.json

# Stage 2 submission
python run.py --submission data/SampleSubmissionStage2.csv --no-cv

# With market odds CSV (columns: ID, OddsA_American)
python run.py --odds market_odds.csv --no-cv

# Feature importance pruning (keep top N features)
python run.py --prune 60 --no-cv
"""
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from src.pipeline import build_matchup_dataset, build_predict_features, load_data
from src.models   import get_feature_cols, temporal_cv, train_final_models, predict_ensemble
from src.models.tune       import tune_xgb, tune_lgb
from src.models.importance import run_importance_analysis
from src.betting  import build_betting_report


def main(args):
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    Path("submissions").mkdir(exist_ok=True)

    # ── 1. Build training dataset ──────────────────────────────────────────
    print("\n=== Building training dataset ===")
    train_df, team_feats, seed_hist = build_matchup_dataset(data_dir=args.data_dir)
    feature_cols = get_feature_cols(train_df)
    print(f"Features: {len(feature_cols)}")

    # ── 2. Hyperparameter tuning (optional) ────────────────────────────────
    xgb_params = None
    lgb_params = None

    if args.tune:
        print(f"\n=== Tuning XGBoost ({args.tune_trials} trials) ===")
        xgb_params = tune_xgb(train_df, feature_cols,
                               n_trials=args.tune_trials,
                               save_path="submissions/best_xgb_params.json")
        print(f"\n=== Tuning LightGBM ({args.tune_trials} trials) ===")
        lgb_params = tune_lgb(train_df, feature_cols,
                               n_trials=args.tune_trials,
                               save_path="submissions/best_lgb_params.json")

    elif args.tuned_params:
        p = Path(args.tuned_params)
        if p.exists():
            xgb_params = json.loads(p.read_text())
            print(f"Loaded tuned XGB params from {p}")
        lgb_p = Path("submissions/best_lgb_params.json")
        if lgb_p.exists():
            lgb_params = json.loads(lgb_p.read_text())
            print(f"Loaded tuned LGB params from {lgb_p}")

    # ── 3. Temporal cross-validation ───────────────────────────────────────
    cv_results = None
    if not args.no_cv:
        print("\n=== Temporal Cross-Validation ===")
        cv_results = temporal_cv(train_df, feature_cols)
        cv_results.to_csv(f"submissions/cv_results_{ts}.csv", index=False)

    # ── 4. Train final models ───────────────────────────────────────────────
    print("\n=== Training final models ===")
    models = train_final_models(
        train_df, feature_cols,
        xgb_params=xgb_params,
        lgb_params=lgb_params,
    )

    # ── 5. Feature importance + optional pruning ────────────────────────────
    last_season = train_df["Season"].max()
    imp_df, pruned_cols = run_importance_analysis(
        train_df, models, feature_cols,
        val_season=last_season,
        top_n=args.prune if args.prune else len(feature_cols),
    )

    if args.prune and args.prune < len(feature_cols):
        print(f"\nRe-training with {len(pruned_cols)} pruned features ...")
        models = train_final_models(
            train_df, pruned_cols,
            xgb_params=xgb_params,
            lgb_params=lgb_params,
        )
        feature_cols = pruned_cols

    # ── 6. Generate submission ──────────────────────────────────────────────
    print(f"\n=== Generating submission from {args.submission} ===")
    pred_df = build_predict_features(
        data_dir=args.data_dir,
        submission_path=args.submission,
        tf=team_feats,
        seed_hist=seed_hist,
    )

    X_pred = pred_df[feature_cols].fillna(-999)
    model_probs = {
        name: m.predict_proba(X_pred)[:, 1]
        for name, m in models.items()
    }
    ensemble = predict_ensemble(models, X_pred)

    sub = pd.DataFrame({"ID": pred_df["ID"], "Pred": ensemble})
    sub_path = f"submissions/submission_{ts}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"Submission saved -> {sub_path}  (shape: {sub.shape})")

    # ── 7. Market odds (optional) ───────────────────────────────────────────
    market_odds_a = None
    if args.odds:
        odds_path = Path(args.odds)
        if odds_path.exists():
            odds_df = pd.read_csv(odds_path)
            # Expected columns: ID, OddsA_American
            merged  = pred_df[["ID"]].merge(odds_df, on="ID", how="left")
            market_odds_a = merged["OddsA_American"].values
            print(f"Loaded market odds for {(~np.isnan(market_odds_a)).sum()} matchups")
        else:
            print(f"WARNING: odds file not found: {args.odds}")

    # ── 8. Betting report ───────────────────────────────────────────────────
    print("\n=== Generating betting report ===")
    data = load_data(args.data_dir)
    bet_df = build_betting_report(
        matchup_df=pred_df,
        ensemble_probs=ensemble,
        model_probs=model_probs,
        team_names=data["teams"],
        market_odds_a=market_odds_a,
        kelly_frac=args.kelly_frac,
    )

    # Attach CV results for the dashboard
    if cv_results is not None:
        cv_results.to_csv(f"submissions/cv_results_{ts}.csv", index=False)

    bet_path = f"submissions/betting_report_{ts}.csv"
    bet_df.to_csv(bet_path, index=False)
    imp_df.to_csv(f"submissions/feature_importance_{ts}.csv", index=False)
    print(f"Betting report saved    -> {bet_path}")
    print(f"Feature importance saved -> submissions/feature_importance_{ts}.csv")

    # Also save a "latest" symlink for the dashboard
    Path("submissions/latest_betting_report.csv").unlink(missing_ok=True)
    bet_df.to_csv("submissions/latest_betting_report.csv", index=False)
    if cv_results is not None:
        cv_results.to_csv("submissions/latest_cv_results.csv", index=False)
    imp_df.to_csv("submissions/latest_feature_importance.csv", index=False)

    # Print top certainty matchups
    print("\n=== Top 20 High-Certainty Matchups ===")
    display_cols = ["Season", "TeamA_Name", "TeamB_Name",
                    "P_TeamA", "Certainty", "Certainty_Tier"]
    if market_odds_a is not None:
        display_cols += ["Model_Edge", "Kelly_Fraction"]
    display_cols = [c for c in display_cols if c in bet_df.columns]
    print(bet_df[display_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",    default="data")
    parser.add_argument("--submission",  default="data/SampleSubmissionStage1.csv")
    parser.add_argument("--no-cv",       action="store_true")
    parser.add_argument("--tune",        action="store_true",
                        help="Run Optuna hyperparameter tuning")
    parser.add_argument("--tune-trials", type=int, default=80)
    parser.add_argument("--tuned-params",default=None,
                        help="Path to saved XGB params JSON")
    parser.add_argument("--prune",       type=int, default=None,
                        help="Keep top-N features by importance")
    parser.add_argument("--odds",        default=None,
                        help="CSV with market odds (cols: ID, OddsA_American)")
    parser.add_argument("--kelly-frac",  type=float, default=0.25,
                        help="Fractional Kelly multiplier (default 0.25)")
    main(parser.parse_args())
