"""
Main entry point.

Usage
-----
# Full pipeline: CV + submission + betting report
python run.py

# Skip CV (faster)
python run.py --no-cv

# Stage 2 submission
python run.py --submission data/SampleSubmissionStage2.csv
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from src.pipeline import build_matchup_dataset, build_predict_features, load_data
from src.models   import get_feature_cols, temporal_cv, train_final_models, predict_ensemble
from src.betting  import build_betting_report


def main(args):
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    Path("submissions").mkdir(exist_ok=True)

    # ── 1. Build training dataset ──────────────────────────────────────────
    print("\n=== Building training dataset ===")
    train_df, team_feats, seed_hist = build_matchup_dataset(data_dir=args.data_dir)
    feature_cols = get_feature_cols(train_df)
    print(f"Features: {len(feature_cols)}")

    # ── 2. Temporal cross-validation ───────────────────────────────────────
    cv_results = None
    if not args.no_cv:
        print("\n=== Temporal Cross-Validation ===")
        cv_results = temporal_cv(train_df, feature_cols)
        cv_results.to_csv(f"submissions/cv_results_{ts}.csv", index=False)

    # ── 3. Train final models ───────────────────────────────────────────────
    print("\n=== Training final models ===")
    models = train_final_models(train_df, feature_cols)

    # ── 4. Generate submission ──────────────────────────────────────────────
    print(f"\n=== Generating submission from {args.submission} ===")
    pred_df = build_predict_features(
        data_dir=args.data_dir,
        submission_path=args.submission,
        tf=team_feats,
        seed_hist=seed_hist,
    )

    X_pred = pred_df[feature_cols].fillna(-999)

    # Individual model preds
    model_probs = {
        name: m.predict_proba(X_pred)[:, 1]
        for name, m in models.items()
    }
    ensemble = predict_ensemble(models, X_pred)

    sub = pd.DataFrame({"ID": pred_df["ID"], "Pred": ensemble})
    sub_path = f"submissions/submission_{ts}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"Submission saved -> {sub_path}  (shape: {sub.shape})")

    # ── 5. Betting report ───────────────────────────────────────────────────
    print("\n=== Generating betting report ===")
    data = load_data(args.data_dir)
    bet_df = build_betting_report(
        matchup_df=pred_df,
        ensemble_probs=ensemble,
        model_probs=model_probs,
        team_names=data["teams"],
    )
    bet_path = f"submissions/betting_report_{ts}.csv"
    bet_df.to_csv(bet_path, index=False)
    print(f"Betting report saved -> {bet_path}")

    # Print top certainty matchups
    print("\n=== Top 20 High-Certainty Matchups ===")
    display_cols = ["Season", "TeamA_Name", "TeamB_Name",
                    "P_TeamA", "Certainty", "Certainty_Tier"]
    display_cols = [c for c in display_cols if c in bet_df.columns]
    print(bet_df[display_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",   default="data")
    parser.add_argument("--submission", default="data/SampleSubmissionStage1.csv")
    parser.add_argument("--no-cv",      action="store_true")
    main(parser.parse_args())
