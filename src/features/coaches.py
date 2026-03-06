"""
Coach and conference features.

Coach features
--------------
- CoachTenure        : seasons this coach has been at this team (as of this season)
- CoachWinPct        : coach's all-time regular-season win %
- CoachTourneyApps   : career tournament appearances
- CoachTourneyWins   : career tournament game wins
- CoachTourneyWinPct : career tournament win %
- CoachIsNew         : 1 if first season with this team
- CoachFinalFour     : career Final Four appearances

Conference features
-------------------
- ConfStrength_WinPct  : conference's avg team win % that season
- ConfStrength_NetRtg  : conference's avg team net rating that season
- ConfTourneyApps      : how many teams from this conf are in the tournament
- IsMajorConf          : 1 if Power 6 conference
"""
import pandas as pd
import numpy as np


_POWER_CONFERENCES = {"acc", "big10", "big12", "sec", "pac12", "be"}   # BE = Big East


def build_coach_features(
    coaches: pd.DataFrame,
    tourney_compact: pd.DataFrame,
    reg_compact: pd.DataFrame,
) -> pd.DataFrame:
    """
    Returns one row per (Season, TeamID) with coach-based features.
    """
    df = coaches.copy()

    # Keep the end-of-season coach (LastDayNum = 154 or max for that season)
    # Multiple coaches can appear in one season (mid-season change)
    # Take the one with the largest LastDayNum
    df = (
        df.sort_values("LastDayNum")
        .groupby(["Season", "TeamID"])
        .last()
        .reset_index()
    )

    # ── Coach tenure: count prior seasons with same team ───────────────────
    df_sorted = df.sort_values(["TeamID", "CoachName", "Season"])

    # Mark consecutive seasons with same coach at same team
    df_sorted["CoachChange"] = (
        (df_sorted["CoachName"] != df_sorted["CoachName"].shift(1)) |
        (df_sorted["TeamID"]   != df_sorted["TeamID"].shift(1))
    ).astype(int)
    df_sorted["TenureGroup"] = df_sorted["CoachChange"].cumsum()
    df_sorted["CoachTenure"] = df_sorted.groupby("TenureGroup").cumcount() + 1
    df_sorted["CoachIsNew"]  = (df_sorted["CoachTenure"] == 1).astype(int)

    # ── Coach career stats (up to but NOT including this season) ───────────
    # Regular season win %
    reg_wins = _coach_reg_stats(df_sorted, reg_compact)
    # Tournament stats
    tourney_stats = _coach_tourney_stats(df_sorted, tourney_compact)

    out = (
        df_sorted[["Season", "TeamID", "CoachName", "CoachTenure", "CoachIsNew"]]
        .merge(reg_wins,      on=["Season", "CoachName"], how="left")
        .merge(tourney_stats, on=["Season", "CoachName"], how="left")
    )

    out["CoachWinPct"]        = out["CoachWinPct"].fillna(0.5)
    out["CoachTourneyApps"]   = out["CoachTourneyApps"].fillna(0)
    out["CoachTourneyWins"]   = out["CoachTourneyWins"].fillna(0)
    out["CoachTourneyWinPct"] = out["CoachTourneyWinPct"].fillna(0)
    out["CoachFinalFour"]     = out["CoachFinalFour"].fillna(0)

    return out[[
        "Season", "TeamID",
        "CoachTenure", "CoachIsNew", "CoachWinPct",
        "CoachTourneyApps", "CoachTourneyWins", "CoachTourneyWinPct",
        "CoachFinalFour",
    ]]


def _coach_reg_stats(coach_df: pd.DataFrame, reg_compact: pd.DataFrame) -> pd.DataFrame:
    """Career regular-season win % per coach, BEFORE each season (no data leak)."""
    # Map coach to team season
    coach_team = coach_df[["Season", "TeamID", "CoachName"]].copy()

    wins = reg_compact[["Season", "WTeamID"]].rename(columns={"WTeamID": "TeamID"})
    wins["Win"] = 1
    loss = reg_compact[["Season", "LTeamID"]].rename(columns={"LTeamID": "TeamID"})
    loss["Win"] = 0
    games = pd.concat([wins, loss])

    games = games.merge(coach_team, on=["Season", "TeamID"], how="left")

    # Cumulative stats UP TO (but not including) this season
    coach_season = (
        games.groupby(["Season", "CoachName"])["Win"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "WinPct_this", "count": "G_this"})
    )

    # Expand to cumulative pre-season stats
    records = []
    coach_agg: dict[str, dict] = {}
    for season in sorted(coach_season["Season"].unique()):
        subset = coach_season[coach_season["Season"] == season]
        for _, row in subset.iterrows():
            coach = row["CoachName"]
            prior = coach_agg.get(coach, {"total_wins": 0, "total_games": 0})
            career_winpct = (
                prior["total_wins"] / prior["total_games"]
                if prior["total_games"] > 0 else 0.5
            )
            records.append({
                "Season": season,
                "CoachName": coach,
                "CoachWinPct": career_winpct,
            })
            coach_agg[coach] = {
                "total_wins":  prior["total_wins"]  + row["WinPct_this"] * row["G_this"],
                "total_games": prior["total_games"] + row["G_this"],
            }

    return pd.DataFrame(records)


def _coach_tourney_stats(coach_df: pd.DataFrame, tourney_compact: pd.DataFrame) -> pd.DataFrame:
    """Career tournament stats per coach, BEFORE each season."""
    coach_team = coach_df[["Season", "TeamID", "CoachName"]].copy()

    # Tournament appearances = unique (Season, TeamID) combos
    wins = tourney_compact[["Season", "WTeamID", "DayNum"]].rename(columns={"WTeamID": "TeamID"})
    wins["TourneyWin"] = 1
    loss = tourney_compact[["Season", "LTeamID", "DayNum"]].rename(columns={"LTeamID": "TeamID"})
    loss["TourneyWin"] = 0

    tgames = pd.concat([wins, loss])
    tgames = tgames.merge(coach_team, on=["Season", "TeamID"], how="left")

    # Final Four = DayNum >= 152 (semi-finals)
    tgames["FinalFour"] = (tgames["DayNum"] >= 152).astype(int)

    by_coach_season = (
        tgames.groupby(["Season", "CoachName"])
        .agg(
            TourneyApps=("TeamID", "nunique"),
            TourneyWins=("TourneyWin", "sum"),
            FinalFour=("FinalFour", "max"),
        )
        .reset_index()
    )

    records = []
    coach_agg: dict[str, dict] = {}
    for season in sorted(by_coach_season["Season"].unique()):
        subset = by_coach_season[by_coach_season["Season"] == season]
        for _, row in subset.iterrows():
            coach = row["CoachName"]
            prior = coach_agg.get(coach, {"apps": 0, "wins": 0, "ff": 0, "games": 0})
            records.append({
                "Season": season,
                "CoachName": coach,
                "CoachTourneyApps":   prior["apps"],
                "CoachTourneyWins":   prior["wins"],
                "CoachTourneyWinPct": prior["wins"] / max(prior["games"], 1),
                "CoachFinalFour":     prior["ff"],
            })
            coach_agg[coach] = {
                "apps":  prior["apps"]  + row["TourneyApps"],
                "wins":  prior["wins"]  + row["TourneyWins"],
                "ff":    prior["ff"]    + row["FinalFour"],
                "games": prior["games"] + row["TourneyApps"] * 2,  # approx
            }

    return pd.DataFrame(records)


def build_conference_features(
    conf_teams: pd.DataFrame,
    team_stats: pd.DataFrame,        # output of build_team_season_stats
    tourney_seeds: pd.DataFrame,
) -> pd.DataFrame:
    """
    Returns one row per (Season, TeamID) with conference strength features.
    """
    df = conf_teams.copy()
    df["ConfAbbrev"] = df["ConfAbbrev"].str.lower().str.strip()
    df["IsMajorConf"] = df["ConfAbbrev"].isin(_POWER_CONFERENCES).astype(int)

    # Merge in team stats to compute conference-level aggregates
    if "WinPct" in team_stats.columns and "NetRtg_mean" in team_stats.columns:
        stats_sub = team_stats[["Season", "TeamID", "WinPct", "NetRtg_mean"]].copy()
    elif "WinPct" in team_stats.columns:
        stats_sub = team_stats[["Season", "TeamID", "WinPct"]].copy()
        stats_sub["NetRtg_mean"] = 0.0
    else:
        stats_sub = team_stats[["Season", "TeamID"]].copy()
        stats_sub["WinPct"] = 0.5
        stats_sub["NetRtg_mean"] = 0.0

    merged = df.merge(stats_sub, on=["Season", "TeamID"], how="left")

    conf_agg = (
        merged.groupby(["Season", "ConfAbbrev"])
        .agg(
            ConfStrength_WinPct=("WinPct",      "mean"),
            ConfStrength_NetRtg=("NetRtg_mean", "mean"),
            ConfSize=("TeamID", "count"),
        )
        .reset_index()
    )

    # Tournament appearances per conference per season
    tourney_conf = (
        tourney_seeds[["Season", "TeamID"]]
        .merge(df[["Season", "TeamID", "ConfAbbrev"]], on=["Season", "TeamID"], how="left")
        .groupby(["Season", "ConfAbbrev"])["TeamID"]
        .count()
        .reset_index(name="ConfTourneyApps")
    )

    conf_agg = conf_agg.merge(tourney_conf, on=["Season", "ConfAbbrev"], how="left")
    conf_agg["ConfTourneyApps"] = conf_agg["ConfTourneyApps"].fillna(0)

    out = df[["Season", "TeamID", "ConfAbbrev", "IsMajorConf"]].merge(
        conf_agg.drop(columns=["ConfAbbrev"], errors="ignore")
        .merge(conf_agg[["Season", "ConfAbbrev"]], left_index=True, right_index=True, how="left")
        if False else conf_agg,
        on=["Season", "ConfAbbrev"],
        how="left",
    )

    return out[[
        "Season", "TeamID", "IsMajorConf",
        "ConfStrength_WinPct", "ConfStrength_NetRtg",
        "ConfSize", "ConfTourneyApps",
    ]]
