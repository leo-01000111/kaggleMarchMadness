"""
Seed-based features.
Converts seed strings like 'W01', 'X04', 'Y12a' into numeric values
and computes historical seed matchup win rates.
"""
import pandas as pd
import numpy as np
import re


def parse_seed(seed_str: str) -> int:
    """Extract numeric seed from strings like 'W01', 'Y12a', 'Z16b'."""
    m = re.search(r"\d+", str(seed_str))
    return int(m.group()) if m else 16


def build_seed_features(seeds: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per (Season, TeamID) with:
      - SeedNum : integer seed (1-16)
      - SeedRegion : region letter
      - PlayIn : 1 if play-in game seed (a/b suffix)
    """
    df = seeds.copy()
    df["SeedNum"]    = df["Seed"].apply(parse_seed)
    df["SeedRegion"] = df["Seed"].str[0]
    df["PlayIn"]     = df["Seed"].str.contains(r"[ab]$", regex=True).astype(int)
    return df[["Season", "TeamID", "SeedNum", "SeedRegion", "PlayIn"]]


def build_seed_matchup_features(
    seeds: pd.DataFrame,
    tourney_compact: pd.DataFrame,
) -> pd.DataFrame:
    """
    Historical win rate by seed matchup (e.g. seed 1 vs 16 historically = 1.0).
    Returns lookup table (SeedNum_A, SeedNum_B) -> historical win rate for A.
    Only pairs where A < B (consistent with submission format).
    """
    seed_map = (
        seeds[["Season", "TeamID", "Seed"]]
        .assign(SeedNum=lambda df: df["Seed"].apply(parse_seed))
    )

    df = tourney_compact.merge(
        seed_map.rename(columns={"TeamID": "WTeamID", "SeedNum": "WSeed"}),
        on=["Season", "WTeamID"],
    ).merge(
        seed_map.rename(columns={"TeamID": "LTeamID", "SeedNum": "LSeed"}),
        on=["Season", "LTeamID"],
    )

    # Normalise so lower seed is always TeamA
    df["SeedA"] = df[["WSeed", "LSeed"]].min(axis=1)
    df["SeedB"] = df[["WSeed", "LSeed"]].max(axis=1)
    df["AWon"]  = (df["WSeed"] < df["LSeed"]).astype(int)   # lower seed won

    hist = (
        df.groupby(["SeedA", "SeedB"])["AWon"]
        .agg(SeedMatchup_WinRate="mean", SeedMatchup_N="count")
        .reset_index()
    )
    return hist
