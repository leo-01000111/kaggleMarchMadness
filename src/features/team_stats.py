"""
Season-level team statistics aggregated from detailed box score results.
Produces per-team offensive/defensive ratings and the Four Factors.
"""
import pandas as pd
import numpy as np


def build_team_season_stats(detailed_results: pd.DataFrame) -> pd.DataFrame:
    """
    Given detailed results (regular season or tourney), compute per-team
    season-level aggregated stats. Returns one row per (Season, TeamID).
    """
    df = detailed_results.copy()

    # ── Stack winner and loser into a single long-format frame ──────────────
    winner_cols = {
        "WTeamID": "TeamID", "WScore": "Score", "LScore": "OppScore",
        "WFGM": "FGM", "WFGA": "FGA", "WFGM3": "FGM3", "WFGA3": "FGA3",
        "WFTM": "FTM", "WFTA": "FTA", "WOR": "OR", "WDR": "DR",
        "WAst": "Ast", "WTO": "TO", "WStl": "Stl", "WBlk": "Blk",
        "WPF": "PF",
        "LTeamID": "OppTeamID", "LFGM": "OppFGM", "LFGA": "OppFGA",
        "LFGM3": "OppFGM3", "LFGA3": "OppFGA3", "LFTM": "OppFTM",
        "LFTA": "OppFTA", "LOR": "OppOR", "LDR": "OppDR",
    }
    loser_cols = {
        "LTeamID": "TeamID", "LScore": "Score", "WScore": "OppScore",
        "LFGM": "FGM", "LFGA": "FGA", "LFGM3": "FGM3", "LFGA3": "FGA3",
        "LFTM": "FTM", "LFTA": "FTA", "LOR": "OR", "LDR": "DR",
        "LAst": "Ast", "LTO": "TO", "LStl": "Stl", "LBlk": "Blk",
        "LPF": "PF",
        "WTeamID": "OppTeamID", "WFGM": "OppFGM", "WFGA": "OppFGA",
        "WFGM3": "OppFGM3", "WFGA3": "OppFGA3", "WFTM": "OppFTM",
        "WFTA": "OppFTA", "WOR": "OppOR", "WDR": "OppDR",
    }

    base_cols = ["Season", "DayNum", "NumOT"]

    w = df[base_cols + list(winner_cols.keys())].rename(columns=winner_cols)
    w["Win"] = 1
    l = df[base_cols + list(loser_cols.keys())].rename(columns=loser_cols)
    l["Win"] = 0

    long = pd.concat([w, l], ignore_index=True)

    # ── Possessions (Dean Oliver formula) ──────────────────────────────────
    long["Poss"] = (
        long["FGA"] - long["OR"] + long["TO"] + 0.475 * long["FTA"]
    )
    long["OppPoss"] = (
        long["OppFGA"] - long["OppOR"] + long["TO"] + 0.475 * long["OppFTA"]
    )

    # ── Four Factors (offensive) ────────────────────────────────────────────
    long["eFGPct"]  = (long["FGM"] + 0.5 * long["FGM3"]) / long["FGA"].clip(1)
    long["TORatio"] = long["TO"] / long["Poss"].clip(1)
    long["ORPct"]   = long["OR"] / (long["OR"] + long["OppDR"]).clip(1)
    long["FTRate"]  = long["FTM"] / long["FGA"].clip(1)

    # ── Four Factors (defensive) ────────────────────────────────────────────
    long["Def_eFGPct"]  = (long["OppFGM"] + 0.5 * long["OppFGM3"]) / long["OppFGA"].clip(1)
    long["Def_TORatio"] = long["TO"] / long["OppPoss"].clip(1)   # opponent's turnovers
    long["Def_ORPct"]   = long["OppOR"] / (long["OppOR"] + long["DR"]).clip(1)
    long["Def_FTRate"]  = long["OppFTM"] / long["OppFGA"].clip(1)

    # ── Offensive / Defensive Efficiency ───────────────────────────────────
    long["OffRtg"] = long["Score"]    / long["Poss"].clip(1)    * 100
    long["DefRtg"] = long["OppScore"] / long["OppPoss"].clip(1) * 100
    long["NetRtg"] = long["OffRtg"] - long["DefRtg"]

    # ── Aggregate per Season/Team ───────────────────────────────────────────
    agg_cols = [
        "Score", "OppScore", "Win", "Poss",
        "eFGPct", "TORatio", "ORPct", "FTRate",
        "Def_eFGPct", "Def_TORatio", "Def_ORPct", "Def_FTRate",
        "OffRtg", "DefRtg", "NetRtg",
        "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA",
        "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF",
    ]
    agg = (
        long.groupby(["Season", "TeamID"])[agg_cols]
        .agg(["mean", "std"])
    )
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg["WinPct"] = agg["Win_mean"]   # already 0-1

    # ── Recent-form: last-N-games stats (default N=10) ─────────────────────
    recent = build_recent_form(long, n_games=10)
    agg = agg.merge(recent, on=["Season", "TeamID"], how="left")

    return agg


def build_recent_form(long: pd.DataFrame, n_games: int = 10) -> pd.DataFrame:
    """Last-N games stats per (Season, TeamID), sorted by DayNum."""
    long_sorted = long.sort_values(["Season", "TeamID", "DayNum"])
    recent = (
        long_sorted
        .groupby(["Season", "TeamID"])
        .tail(n_games)
        .groupby(["Season", "TeamID"])
        [["Score", "OppScore", "Win", "NetRtg", "eFGPct", "Def_eFGPct"]]
        .mean()
        .rename(columns=lambda c: f"Recent_{c}")
        .reset_index()
    )
    return recent
