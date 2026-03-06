"""
Massey Ordinals feature extraction.
Pivots the 100+ ranking systems into per-team features:
  - Mean / std / min rank across all systems
  - Individual KenPom, NET, BPI, SAG, MOR ranks where available
  - Uses the last snapshot before tournament (configurable DayNum cutoff)
"""
import pandas as pd
import numpy as np


# Systems to keep as individual features (most predictive based on literature)
_PRIORITY_SYSTEMS = ["POM", "NET", "BPI", "SAG", "MOR", "KPK", "DOL", "WOL",
                     "COL", "RPI", "RTH", "AP", "USA"]

# Tournament typically starts around day 132-136
_CUTOFF_DAY = 133


def build_massey_features(
    massey: pd.DataFrame,
    cutoff_day: int = _CUTOFF_DAY,
) -> pd.DataFrame:
    """
    Returns one row per (Season, TeamID) with aggregated ranking features.

    Parameters
    ----------
    massey : DataFrame with columns
        Season, RankingDayNum, SystemName, TeamID, OrdinalRank
    cutoff_day : last day to include rankings from (pre-tournament snapshot)
    """
    df = massey[massey["RankingDayNum"] <= cutoff_day].copy()

    # Take the most recent ranking per system per team per season
    df = (
        df.sort_values("RankingDayNum")
        .groupby(["Season", "TeamID", "SystemName"])
        .last()
        .reset_index()
    )

    # ── Aggregate stats across ALL systems ─────────────────────────────────
    agg = (
        df.groupby(["Season", "TeamID"])["OrdinalRank"]
        .agg(
            Massey_mean="mean",
            Massey_std="std",
            Massey_min="min",
            Massey_median="median",
            Massey_pct25=lambda x: x.quantile(0.25),
        )
        .reset_index()
    )

    # ── Individual priority systems ─────────────────────────────────────────
    available = df["SystemName"].unique()
    keep = [s for s in _PRIORITY_SYSTEMS if s in available]

    pivot = (
        df[df["SystemName"].isin(keep)]
        .pivot_table(
            index=["Season", "TeamID"],
            columns="SystemName",
            values="OrdinalRank",
            aggfunc="last",
        )
        .reset_index()
    )
    pivot.columns = ["Season", "TeamID"] + [
        f"Rank_{c}" for c in pivot.columns[2:]
    ]

    # Count how many systems have ranked the team
    n_systems = (
        df.groupby(["Season", "TeamID"])["SystemName"]
        .nunique()
        .reset_index(name="Massey_n_systems")
    )

    out = agg.merge(pivot,     on=["Season", "TeamID"], how="left")
    out = out.merge(n_systems, on=["Season", "TeamID"], how="left")

    return out
