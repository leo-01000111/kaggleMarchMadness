"""
Betting certainty scoring module.

Produces two outputs per matchup:
  1. certainty_score   : model confidence (distance from 0.5, adjusted for
                         calibration and ensemble agreement)
  2. kelly_fraction    : Kelly criterion bet sizing given estimated edge
                         (requires market odds input)

Interpretation guide
--------------------
certainty_score ∈ [0, 1]
  0.0  -> coin flip, model has no edge
  1.0  -> near-certain outcome

kelly_fraction ∈ [0, 1]
  Fraction of bankroll to wager per Kelly criterion.
  Recommended to use fractional Kelly (e.g., 0.25× full Kelly).
"""
import numpy as np
import pandas as pd


# ── Core certainty metrics ───────────────────────────────────────────────────

def certainty_score(
    probs: np.ndarray,
    model_probs: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """
    Certainty score combining:
      - Distance from 0.5  (primary signal)
      - Ensemble agreement  (low variance = higher certainty)

    Parameters
    ----------
    probs       : ensemble probability array P(TeamA wins)
    model_probs : dict of individual model probabilities for variance estimate

    Returns
    -------
    scores ∈ [0, 1]
    """
    edge = np.abs(probs - 0.5) * 2   # 0 = even money, 1 = certain

    if model_probs and len(model_probs) > 1:
        stacked = np.stack(list(model_probs.values()), axis=1)   # (n, k)
        ensemble_var = stacked.var(axis=1)
        # Higher variance -> lower certainty; normalise to [0,1]
        max_var = 0.25   # max possible variance for binary [0,1] preds
        agreement = 1.0 - (ensemble_var / max_var)
        score = 0.7 * edge + 0.3 * agreement
    else:
        score = edge

    return np.clip(score, 0.0, 1.0)


def certainty_tier(scores: np.ndarray) -> list[str]:
    """Label certainty scores into human-readable tiers."""
    tiers = []
    for s in scores:
        if   s >= 0.80: tiers.append("STRONG")
        elif s >= 0.60: tiers.append("MEDIUM")
        elif s >= 0.40: tiers.append("LEAN")
        else:           tiers.append("SKIP")
    return tiers


# ── Kelly criterion ──────────────────────────────────────────────────────────

def american_to_decimal(odds: float) -> float:
    """Convert American odds (+150, -110) to decimal (2.50, 1.91)."""
    if odds > 0:
        return odds / 100 + 1
    else:
        return 100 / abs(odds) + 1


def kelly_fraction(
    model_prob: float,
    decimal_odds: float,
    fraction: float = 0.25,
) -> float:
    """
    Fractional Kelly criterion.

    Parameters
    ----------
    model_prob   : model's estimated win probability
    decimal_odds : payout including stake (e.g. 2.0 = even money)
    fraction     : Kelly fraction to use (0.25 = quarter-Kelly, recommended)

    Returns
    -------
    fraction of bankroll to wager (0 if negative edge)
    """
    b = decimal_odds - 1   # net odds
    q = 1 - model_prob
    kelly = (b * model_prob - q) / b
    return max(0.0, kelly * fraction)


# ── Full betting report ──────────────────────────────────────────────────────

def build_betting_report(
    matchup_df: pd.DataFrame,
    ensemble_probs: np.ndarray,
    model_probs: dict[str, np.ndarray] | None = None,
    team_names: pd.DataFrame | None = None,       # TeamID -> TeamName
    market_odds_a: np.ndarray | None = None,      # American odds for TeamA
    kelly_frac: float = 0.25,
) -> pd.DataFrame:
    """
    Produce a full betting report DataFrame.

    Parameters
    ----------
    matchup_df    : must contain Season, TeamA, TeamB columns
    ensemble_probs: P(TeamA wins) from ensemble
    model_probs   : dict of individual model probabilities
    team_names    : optional DataFrame with columns TeamID, TeamName
    market_odds_a : optional American odds for TeamA (e.g. -110, +150)
    kelly_frac    : fractional Kelly multiplier

    Returns
    -------
    DataFrame with one row per matchup, sorted by certainty_score descending
    """
    df = matchup_df[["Season", "TeamA", "TeamB"]].copy()
    df["P_TeamA"]   = ensemble_probs
    df["P_TeamB"]   = 1 - ensemble_probs
    df["Predicted_Winner"] = np.where(ensemble_probs >= 0.5, "TeamA", "TeamB")

    df["Certainty"]      = certainty_score(ensemble_probs, model_probs)
    df["Certainty_Tier"] = certainty_tier(df["Certainty"].values)

    # Model-level probabilities for transparency
    if model_probs:
        for name, probs in model_probs.items():
            df[f"P_{name}"]   = probs
        stacked = np.stack(list(model_probs.values()), axis=1)
        df["Model_Std"] = stacked.std(axis=1)

    # Team names
    if team_names is not None:
        name_map = team_names.set_index("TeamID")["TeamName"].to_dict()
        df["TeamA_Name"] = df["TeamA"].map(name_map)
        df["TeamB_Name"] = df["TeamB"].map(name_map)

    # Kelly sizing if market odds provided
    if market_odds_a is not None:
        decimal_odds = np.array([
            american_to_decimal(o) for o in market_odds_a
        ])
        df["Market_Odds_A_Decimal"] = decimal_odds
        df["Market_ImpliedProb_A"]  = 1 / decimal_odds
        df["Model_Edge"]            = df["P_TeamA"] - df["Market_ImpliedProb_A"]
        df["Kelly_Fraction"]        = [
            kelly_fraction(p, o, kelly_frac)
            for p, o in zip(df["P_TeamA"], decimal_odds)
        ]
        df["Bet_TeamA"] = df["Kelly_Fraction"] > 0

    return df.sort_values("Certainty", ascending=False).reset_index(drop=True)
