# March Machine Learning Mania 2026

Dual-purpose ML pipeline for the [Kaggle March ML Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) competition.

**Two goals:**
1. Generate calibrated win-probability predictions for Kaggle submission
2. Score every matchup with a **betting certainty score** + Kelly criterion sizing

---

## Project Structure

```
MarchMLMania/
├── data/                          # Raw CSVs from Kaggle
├── src/
│   ├── features/
│   │   ├── team_stats.py          # Box score stats, Four Factors, recent form
│   │   ├── elo.py                 # ELO ratings with MOV multiplier + season carryover
│   │   ├── massey.py              # 100+ external ranking systems (KenPom, NET, BPI…)
│   │   ├── seeds.py               # Seed parsing + historical seed matchup win rates
│   │   └── coaches.py             # Coach tenure/win%/tourney history, conference strength
│   ├── models/
│   │   ├── train.py               # LightGBM + XGBoost + calibrated LR + ensemble
│   │   ├── tune.py                # Optuna hyperparameter tuning
│   │   └── importance.py          # Feature importance analysis + pruning
│   ├── pipeline.py                # Full data assembly (team features → matchup features)
│   └── betting.py                 # Certainty scores + Kelly criterion
├── submissions/                   # All outputs land here
├── app.py                         # Streamlit visual dashboard
├── run.py                         # Main entry point
└── requirements.txt
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Kaggle credentials

The Kaggle v2 API token (format: `KGAT_...`) should be stored at `~/.kaggle/access_token`:

```bash
echo -n "KGAT_your_token_here" > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token
```

### 3. Download competition data

```bash
mkdir data
kaggle competitions download -c march-machine-learning-mania-2026
cd data && unzip march-machine-learning-mania-2026.zip
cd ..
```

> You must accept the competition rules on Kaggle before the download will work.

---

## Usage

### Standard run (CV + submission + betting report)

```bash
python run.py
```

This will:
1. Build all features (stats, ELO, Massey, seeds, coach, conference)
2. Run temporal leave-one-season-out cross-validation
3. Train final ensemble on all data
4. Analyse feature importance, save pruning report
5. Generate `submissions/submission_YYYYMMDD_HHMM.csv`
6. Generate `submissions/betting_report_YYYYMMDD_HHMM.csv`
7. Print top-20 highest-certainty matchups

### Skip cross-validation (faster, ~3 min vs ~8 min)

```bash
python run.py --no-cv
```

### Prune to top-N features (reduces noise, often improves score)

```bash
python run.py --prune 80
```

Trains once to get importance rankings, then re-trains with only the top 80 features.

### Hyperparameter tuning with Optuna (run once, save params)

```bash
# 80 trials each for XGB and LGB — takes 30–60 min
python run.py --tune --tune-trials 80 --no-cv
```

Params are saved to `submissions/best_xgb_params.json` and `submissions/best_lgb_params.json`.

### Use previously tuned parameters

```bash
python run.py --tuned-params submissions/best_xgb_params.json --no-cv
```

### Stage 2 submission (2026 tournament matchups)

```bash
python run.py --submission data/SampleSubmissionStage2.csv --no-cv
```

> Stage 2 is released after Selection Sunday. Swap the submission file and re-run — no other changes needed.

### With market odds (unlocks Kelly criterion sizing)

Create a CSV with columns `ID` and `OddsA_American` (American format, e.g. `-110`, `+150`):

```csv
ID,OddsA_American
2026_1234_5678,-120
2026_1234_6789,+180
```

Then run:

```bash
python run.py --odds market_odds.csv --kelly-frac 0.25
```

`--kelly-frac` sets the fractional Kelly multiplier (default `0.25` = quarter-Kelly, recommended).

### Combine flags

```bash
python run.py \
  --submission data/SampleSubmissionStage2.csv \
  --tuned-params submissions/best_xgb_params.json \
  --prune 80 \
  --odds market_odds.csv \
  --kelly-frac 0.25 \
  --no-cv
```

---

## Visual Dashboard

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**. Automatically loads the most recent run's outputs from `submissions/latest_*.csv`.

### Dashboard tabs

| Tab | What you get |
|-----|--------------|
| **Overview** | KPI cards, certainty tier breakdown pie, probability histogram, model agreement scatter |
| **Matchup Explorer** | Seed-vs-seed heatmap, sortable matchup table with styling, team win-probability bar chart |
| **Betting Opportunities** | Edge distribution, Kelly fraction histogram, edge vs Kelly scatter *(requires `--odds`)* |
| **Model Performance** | Per-season log-loss lines, rolling average, ensemble vs random baseline bar |
| **Feature Importance** | Grouped gain bars, horizontal importance chart, feature group summary table |

### Dashboard filters (sidebar)

- Season selector
- Certainty tier filter (STRONG / MEDIUM / LEAN / SKIP)
- Win probability range slider
- Team focus search

You can also upload any previous run's CSVs directly in the sidebar.

---

## Feature Engineering

| Feature group | Source | Description |
|---------------|--------|-------------|
| **Box score stats** | `MRegularSeasonDetailedResults` | Per-game averages + std: points, FG%, 3P%, FT%, rebounds, assists, turnovers, blocks |
| **Four Factors** | Derived | eFG%, Turnover ratio, Offensive rebound %, Free-throw rate (both offensive & defensive) |
| **Offensive/Defensive efficiency** | Derived | OffRtg, DefRtg, NetRtg (points per 100 possessions, Dean Oliver formula) |
| **Recent form** | Last 10 games | Score, OppScore, Win, NetRtg, eFG%, Def_eFG% — only for the final stretch of the season |
| **ELO ratings** | All compact results | FiveThirtyEight-style ELO with margin-of-victory multiplier and 75% season carryover |
| **Massey ordinals** | `MMasseyOrdinals` | ~100 ranking systems (KenPom, NET, BPI, SAG, MOR, etc.) — mean, std, min, median + individual system ranks |
| **Seeds** | `MNCAATourneySeeds` | Numeric seed, region, play-in flag + historical seed-vs-seed win rates |
| **Coach stats** | `MTeamCoaches` | Tenure at current school, career win%, career tourney appearances/wins/Final Fours, "new coach" flag — all computed with no data leakage |
| **Conference** | `MTeamConferences` | Conference avg win% and net rating, conference size, tournament appearances, Power-6 flag |

All per-team features are converted to **matchup-level difference features** (`D_feature = TeamA_feature - TeamB_feature`) plus raw `A_` and `B_` values for each team.

---

## Model Architecture

Three models are trained and averaged into a weighted ensemble:

| Model | Role |
|-------|------|
| **XGBoost** | Primary model — strongest individual log-loss |
| **LightGBM** | Secondary tree model — fast, catches different patterns |
| **Calibrated Logistic Regression** | Isotonic-calibrated LR — keeps ensemble anchored near true probabilities |

Ensemble prediction is clipped to `[0.05, 0.95]` to avoid extreme log-loss penalties.

### Cross-validation strategy

Temporal leave-one-season-out CV: train on all seasons before year T, validate on year T. This mirrors the real prediction task — predicting future tournaments from past data only.

### Typical CV performance (2004–2025 seasons with full features)

| Model | Mean log-loss |
|-------|--------------|
| XGBoost | ~0.52 |
| Ensemble | ~0.53 |
| LightGBM | ~0.55 |
| Log. Regression | ~0.61 |

> Seasons before 2004 only have compact results (no box scores, no Massey), so those folds are near the random-guess baseline of 0.693.

---

## Betting Module

### Certainty score

Each matchup gets a **certainty score ∈ [0, 1]**:

```
certainty = 0.7 × |P - 0.5| × 2   +   0.3 × ensemble_agreement
```

- `|P - 0.5| × 2` — model's raw conviction (0 = coin-flip, 1 = certain)
- `ensemble_agreement` — inversely proportional to cross-model variance (low disagreement = high agreement)

| Tier | Score range | Meaning |
|------|-------------|---------|
| **STRONG** | ≥ 0.80 | High conviction, models agree |
| **MEDIUM** | 0.60–0.80 | Solid edge |
| **LEAN** | 0.40–0.60 | Slight preference |
| **SKIP** | < 0.40 | Coin-flip territory |

### Kelly criterion (requires market odds)

With market odds provided, the pipeline also computes:

```
edge           = model_prob - market_implied_prob
kelly_fraction = (b × p - q) / b   ×   kelly_frac_multiplier
```

where `b = decimal_odds - 1`, `p = model_prob`, `q = 1 - p`.
Negative Kelly (no edge) returns 0 — never bet against your model.

**Recommendation:** Use `--kelly-frac 0.25` (quarter-Kelly) to account for model uncertainty and avoid overbetting.

---

## Output Files

All outputs go to `submissions/`. The pipeline also writes `latest_*` files for the dashboard.

| File | Contents |
|------|----------|
| `submission_TIMESTAMP.csv` | Kaggle submission (ID, Pred) |
| `betting_report_TIMESTAMP.csv` | Full betting report with certainty scores, Kelly fractions, team names |
| `cv_results_TIMESTAMP.csv` | Per-season log-loss for each model |
| `feature_importance_TIMESTAMP.csv` | Feature gain + permutation importance rankings |
| `best_xgb_params.json` | Saved Optuna-tuned XGB hyperparameters |
| `best_lgb_params.json` | Saved Optuna-tuned LGB hyperparameters |
| `latest_betting_report.csv` | Always points to the most recent betting report (used by dashboard) |

---

## Workflow Summary

```
# First time setup
pip install -r requirements.txt
echo -n "KGAT_..." > ~/.kaggle/access_token
kaggle competitions download -c march-machine-learning-mania-2026

# Tune once (optional, ~30-60 min)
python run.py --tune --tune-trials 80 --no-cv

# Daily run
python run.py --tuned-params submissions/best_xgb_params.json --prune 80

# Launch dashboard
streamlit run app.py

# Stage 2 (after Selection Sunday)
python run.py --submission data/SampleSubmissionStage2.csv \
              --tuned-params submissions/best_xgb_params.json \
              --prune 80 --no-cv
```
