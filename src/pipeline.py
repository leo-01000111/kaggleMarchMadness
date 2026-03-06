"""
Master feature pipeline.

Usage
-----
from src.pipeline import build_matchup_dataset, build_predict_features

# For training (historical tourney games)
train_df = build_matchup_dataset(data_dir="data")

# For submission (sample_submission rows)
pred_df  = build_predict_features(data_dir="data", submission_path="data/SampleSubmissionStage1.csv")
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path

from .features import (
    build_team_season_stats,
    build_elo_ratings,
    build_massey_features,
    build_seed_features,
    build_seed_matchup_features,
)
from .features.coaches import build_coach_features, build_conference_features


# ── Data Loading ─────────────────────────────────────────────────────────────

def load_data(data_dir: str) -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    return {
        "reg_detailed":    pd.read_csv(d / "MRegularSeasonDetailedResults.csv"),
        "reg_compact":     pd.read_csv(d / "MRegularSeasonCompactResults.csv"),
        "tourney_detailed":pd.read_csv(d / "MNCAATourneyDetailedResults.csv"),
        "tourney_compact": pd.read_csv(d / "MNCAATourneyCompactResults.csv"),
        "seeds":           pd.read_csv(d / "MNCAATourneySeeds.csv"),
        "massey":          pd.read_csv(d / "MMasseyOrdinals.csv"),
        "teams":           pd.read_csv(d / "MTeams.csv"),
        "seasons":         pd.read_csv(d / "MSeasons.csv"),
        "coaches":         pd.read_csv(d / "MTeamCoaches.csv"),
        "conf_teams":      pd.read_csv(d / "MTeamConferences.csv"),
        "conferences":     pd.read_csv(d / "Conferences.csv"),
    }


# ── Per-Team Feature Assembly ────────────────────────────────────────────────

def build_team_features(data: dict) -> pd.DataFrame:
    """
    Returns one row per (Season, TeamID) with all features joined.
    """
    print("  -> season stats ...")
    stats = build_team_season_stats(data["reg_detailed"])

    print("  -> ELO ratings ...")
    # Use ALL games (reg + tourney) for ELO continuity
    all_compact = pd.concat(
        [data["reg_compact"], data["tourney_compact"]], ignore_index=True
    ).drop_duplicates()
    elo = build_elo_ratings(all_compact)

    print("  -> Massey ordinals ...")
    massey = build_massey_features(data["massey"])

    print("  -> Seeds ...")
    seeds = build_seed_features(data["seeds"])

    print("  -> Coach features ...")
    coaches = build_coach_features(
        data["coaches"], data["tourney_compact"], data["reg_compact"]
    )

    print("  -> Conference features ...")
    conf = build_conference_features(
        data["conf_teams"], stats, data["seeds"]
    )

    # ── Join everything ──────────────────────────────────────────────────────
    team_feats = (
        stats
        .merge(elo,     on=["Season", "TeamID"], how="left")
        .merge(massey,  on=["Season", "TeamID"], how="left")
        .merge(seeds,   on=["Season", "TeamID"], how="left")
        .merge(coaches, on=["Season", "TeamID"], how="left")
        .merge(conf,    on=["Season", "TeamID"], how="left")
    )

    return team_feats


# ── Matchup Feature Assembly ─────────────────────────────────────────────────

def _make_matchup_row(tf: pd.DataFrame, team_a_id: int, team_b_id: int, season: int) -> pd.Series:
    """
    Merge team-A and team-B features for a single matchup.
    Difference features: A - B for all numeric columns.
    """
    a = tf[(tf["Season"] == season) & (tf["TeamID"] == team_a_id)]
    b = tf[(tf["Season"] == season) & (tf["TeamID"] == team_b_id)]
    return a, b


def build_matchup_features(
    tf: pd.DataFrame,
    matchups: pd.DataFrame,  # columns: Season, TeamA, TeamB
    seed_matchup_hist: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    For each (Season, TeamA, TeamB) row, produce difference features.
    TeamA is always the lower TeamID (consistent with submission format).

    Returns a DataFrame aligned with matchups.
    """
    numeric_cols = tf.select_dtypes(include="number").columns.difference(
        ["Season", "TeamID"]
    ).tolist()

    a_df = tf.rename(columns={c: f"A_{c}" for c in numeric_cols}).rename(
        columns={"TeamID": "TeamA"}
    )
    b_df = tf.rename(columns={c: f"B_{c}" for c in numeric_cols}).rename(
        columns={"TeamID": "TeamB"}
    )

    out = (
        matchups
        .merge(a_df[["Season", "TeamA"] + [f"A_{c}" for c in numeric_cols]],
               on=["Season", "TeamA"], how="left")
        .merge(b_df[["Season", "TeamB"] + [f"B_{c}" for c in numeric_cols]],
               on=["Season", "TeamB"], how="left")
    )

    # Difference features (A minus B)
    for c in numeric_cols:
        out[f"D_{c}"] = out[f"A_{c}"] - out[f"B_{c}"]

    # Seed matchup historical win rate
    if seed_matchup_hist is not None and "A_SeedNum" in out.columns:
        out["SeedA_norm"] = out[["A_SeedNum", "B_SeedNum"]].min(axis=1)
        out["SeedB_norm"] = out[["A_SeedNum", "B_SeedNum"]].max(axis=1)
        out = out.merge(seed_matchup_hist, left_on=["SeedA_norm", "SeedB_norm"],
                        right_on=["SeedA", "SeedB"], how="left")
        # Flip win rate if TeamA has the higher seed (worse)
        flip_mask = out["A_SeedNum"] > out["B_SeedNum"]
        out.loc[flip_mask, "SeedMatchup_WinRate"] = \
            1 - out.loc[flip_mask, "SeedMatchup_WinRate"]

    return out


# ── Training Dataset ─────────────────────────────────────────────────────────

def build_matchup_dataset(data_dir: str = "data") -> pd.DataFrame:
    """
    Returns labelled matchup rows from historical tournament games.
    Target = 1 if lower TeamID won, 0 otherwise.
    """
    print("Loading data ...")
    data = load_data(data_dir)

    print("Building team features ...")
    tf = build_team_features(data)

    print("Building seed matchup history ...")
    seed_hist = build_seed_matchup_features(data["seeds"], data["tourney_compact"])

    print("Assembling training matchups ...")
    tc = data["tourney_compact"].copy()

    # Normalise: TeamA = lower ID
    tc["TeamA"] = tc[["WTeamID", "LTeamID"]].min(axis=1)
    tc["TeamB"] = tc[["WTeamID", "LTeamID"]].max(axis=1)
    tc["Target"] = (tc["WTeamID"] < tc["LTeamID"]).astype(int)

    matchups = tc[["Season", "TeamA", "TeamB", "Target"]].copy()

    df = build_matchup_features(tf, matchups[["Season", "TeamA", "TeamB"]], seed_hist)
    df["Target"] = matchups["Target"].values

    print(f"Training set: {df.shape}")
    return df, tf, seed_hist


# ── Prediction Dataset ───────────────────────────────────────────────────────

def build_predict_features(
    data_dir: str = "data",
    submission_path: str = "data/SampleSubmissionStage1.csv",
    tf: pd.DataFrame | None = None,
    seed_hist: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Builds feature rows for all matchups in the submission file.
    """
    sub = pd.read_csv(submission_path)

    # Parse ID column: YYYY_TeamA_TeamB
    sub[["Season", "TeamA", "TeamB"]] = (
        sub["ID"].str.split("_", expand=True)
        .iloc[:, :3]
        .astype(int)
        .rename(columns={0: "Season", 1: "TeamA", 2: "TeamB"})
    )

    if tf is None or seed_hist is None:
        data = load_data(data_dir)
        tf = build_team_features(data)
        seed_hist = build_seed_matchup_features(data["seeds"], data["tourney_compact"])

    df = build_matchup_features(tf, sub[["Season", "TeamA", "TeamB"]], seed_hist)
    df["ID"] = sub["ID"].values
    return df
