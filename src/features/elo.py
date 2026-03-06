"""
ELO rating system for NCAA basketball.
- Updates game-by-game through regular season and tournament
- Carries over across seasons (with regression to mean)
- Returns end-of-regular-season ELO per (Season, TeamID)
"""
import pandas as pd
import numpy as np


_DEFAULT_K         = 20.0
_DEFAULT_HOME_ADV  = 100.0
_CARRYOVER         = 0.75    # fraction of prior-season ELO kept (rest reverts to 1500)
_INIT_ELO          = 1500.0
_MOV_FACTOR        = True    # apply margin-of-victory multiplier


def _expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def _mov_multiplier(score_diff: int, elo_diff: float) -> float:
    """Margin-of-victory multiplier (FiveThirtyEight style)."""
    return np.log(abs(score_diff) + 1) * (2.2 / (elo_diff * 0.001 + 2.2))


def build_elo_ratings(
    compact_results: pd.DataFrame,
    k: float = _DEFAULT_K,
    home_adv: float = _DEFAULT_HOME_ADV,
    carryover: float = _CARRYOVER,
) -> pd.DataFrame:
    """
    Process all games in chronological order and return a DataFrame with
    end-of-regular-season ELO ratings for each (Season, TeamID).

    Parameters
    ----------
    compact_results : DataFrame with columns
        Season, DayNum, WTeamID, WScore, LTeamID, LScore, WLoc, NumOT
    """
    df = compact_results.sort_values(["Season", "DayNum"]).copy()

    elo: dict[int, float] = {}  # TeamID -> current ELO

    records = []

    prev_season = None
    for _, row in df.iterrows():
        season  = row["Season"]
        wid     = row["WTeamID"]
        lid     = row["LTeamID"]
        wloc    = row["WLoc"]

        # ── Season transition: snapshot ELO, then regress ──────────────────
        if season != prev_season:
            if prev_season is not None:
                # snapshot end-of-prev-season before carryover
                for tid, r in elo.items():
                    records.append({
                        "Season": prev_season,
                        "TeamID": tid,
                        "ELO_end": r,
                    })
            # regression to mean
            elo = {
                tid: carryover * r + (1 - carryover) * _INIT_ELO
                for tid, r in elo.items()
            }
            prev_season = season

        ew = elo.get(wid, _INIT_ELO)
        el = elo.get(lid, _INIT_ELO)

        # home-court adjustment
        if   wloc == "H": ew += home_adv
        elif wloc == "A": ew -= home_adv

        exp_w = _expected(ew, el)

        if _MOV_FACTOR:
            score_diff = row["WScore"] - row["LScore"]
            mult = _mov_multiplier(score_diff, ew - el)
        else:
            mult = 1.0

        delta = k * mult * (1 - exp_w)
        elo[wid] = elo.get(wid, _INIT_ELO) + delta
        elo[lid] = elo.get(lid, _INIT_ELO) - delta

    # snapshot last season
    if prev_season is not None:
        for tid, r in elo.items():
            records.append({
                "Season": prev_season,
                "TeamID": tid,
                "ELO_end": r,
            })

    elo_df = pd.DataFrame(records).drop_duplicates(["Season", "TeamID"])
    return elo_df
