# Football Forecasting Engine

Premier League match probabilities, season simulation and an append-only forecast archive.
It asks whether player information and latent player form improve on a team-only Dixon-Coles model.

## Quick start
    pip install -r requirements.txt
    python -m pytest
    python -m src.evaluation.walk_forward     # backtest (adds the market row if odds download)
    python -m pipelines.update_forecasts      # forecasts + season simulation
    streamlit run dashboard/app.py

## Models
| Model | Description |
|---|---|
| A | Time-weighted Dixon-Coles, Gaussian priors, Laplace approximation |
| B | A plus expected-lineup strength from rolling xG+xA (shrunk to position average) |
| C | A plus expected-lineup strength from a Gamma-Poisson discount filter (latent form) |

## Results (walk-forward, 760 matches, 2024-25 and 2025-26)
| Model | Log loss | Brier |
|---|---|---|
| Historical base rates | 1.0842 | 0.6570 |
| A | 1.0083 | 0.6036 |
| B | 1.0084 | 0.6038 |
| C | 1.0074 | 0.6031 |

A clearly beats the baseline. The B and C differences from A have 95% week-block bootstrap
intervals that include zero, so **no improvement from player information is established**.
Model A therefore stays in production. The decay rate was chosen on 2023-24 with Model A.

**The models have not yet been compared with the market**: closing odds were unreachable when
these results were produced. Running the backtest with access to football-data.co.uk adds it.

## Data
Match and player data: vaastav/Fantasy-Premier-League. Live fixtures and availability: official
FPL API. Odds: football-data.co.uk. Check each source's terms before public display.

## Limitations
- History starts in 2022-23, the first season here with xG and xA.
- The backtest has no historical lineups or injuries; expected minutes come from recent matches.
- Live availability affects only Models B and C.
- Player statistics come from the repository snapshot, which may lag. B, C and the player page
  lag with it.
- Promoted teams start at the league-average prior, which probably flatters them.
- Laplace intervals on a time-weighted likelihood are approximate.
- Model C is a quasi-likelihood filter on attacking output only; no defensive or goalkeeper states.
- Notebooks from the proposed structure are omitted.