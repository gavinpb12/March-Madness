# March Madness Predictor

I predicted the 2026 NCAA men's and women's tournaments with machine learning, simulated the men's bracket, and tested
popular champion rules against the data.

- 2025: built with the Bruin Machine Learning & Analytics (BMLA) team for Kaggle's
  [March Machine Learning Mania 2025](https://kaggle.com/competitions/march-machine-learning-mania-2025).
  The original notebook is `dhara-marchmadness-25.ipynb`.
- 2026: I rebuilt the pipeline in Python, fixed a target-leakage issue, added KenPom/Barttorvik/AP data,
  matchup features and a bracket simulator, and tested the upgraded model on the 2026 tournament.

## Notebooks

| Notebook | Contents |
|---|---|
| `01_data_prep` | Cleans the KenPom/Barttorvik/AP data, maps team names to Kaggle IDs, removes 2026 outcomes |
| `02_champion_trends` | Tests sports-media champion trends and turns the ones that hold up into bracket rules |
| `03_matchup_features` | Tests whether offense-vs-defense style mismatches predict upsets |
| `04_model_validation` | Walk-forward validation, feature-set comparison, the 2025 leakage bug, calibration |
| `05_predict_2026` | 2026 Kaggle predictions, 10,000 bracket simulations, best brackets under the rules, scouting report |
| `06_test_2026` | Scores the 2026 predictions and brackets against what actually happened |

Shared code is in `march_madness/`. `scripts/run_walk_forward.py` handles the validation and
caches results in `outputs/walk_forward/` for notebook 04.

## Method

XGBoost predicts each game's point margin from regular-season and conference tournament data, and a logistic
calibration turns that into a win probability. Every season is scored by a model trained only on earlier
seasons. For brackets, I simulate the men's tournament 10,000 times and
search for the brackets with the highest expected ESPN score that follow the champion-trend rules. Each
bracket includes five first-round upsets, the number the simulations expect for 2026, and the upsets are chosen where the model rates the
underdog well above the share of ESPN brackets picking it, with no more than two from the same seed line.

## Validation

Walk-forward, 2015–2025 (1,315 games).

| | Brier score | Log loss |
|---|---|---|
| Model | 0.167 | 0.497 |
| Seed-only baseline | 0.175 | 0.523 |

- The 2025 notebook's seed override used game results to set probabilities, which made its Brier score look
  about 0.003 better than it really was.
- Style matchups predict upsets in the raw data, but mostly because underdogs with good matchups are better
  teams. Inside the model they tie the simpler version. I kept them since they cost nothing in accuracy and
  let the model shift close games on style.

## 2026 test

| 2026 men's games (67) | Brier score | Log loss |
|---|---|---|
| Model | 0.163 | 0.482 |
| Seed-only baseline | 0.169 | 0.502 |

- The model beat seeds alone and its own 2015–2025 average.
- As a late Kaggle submission, it scored a Brier of 0.132, which would have placed about 775th–800th of 3,485
  entries, roughly the top 23%.
- My main bracket scored 830 ESPN points. It picked Duke, the most popular champion pick on ESPN, and Duke lost
  to UConn by one point in the Elite 8. Chalk scored 1,000, mostly from one coin-flip Final Four pick, and my
  alternate bracket with Michigan as champion scored 1,310.
- Michigan passed every champion-profile check, only two 1-seeds made the Final Four, and two of my five
  upset picks hit.

## To run this project

1. Download the [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data)
   files into `data/`
2. Download Nishaan Amin's [March Madness Data](https://www.kaggle.com/datasets/nishaanamin/march-madness-data)
   (2026 version) into `data/barttorvik26/`
3. `pip install -r requirements.txt`
4. Run `python scripts/run_walk_forward.py` with `base`, `conference`, `all` and `matchup`, then the notebooks in order

## Credits

2025 BMLA March Madness team. Model settings adapted from Kaggle users Raddar and RustyB. KenPom, Barttorvik
and AP data compiled by Nishaan Amin.
