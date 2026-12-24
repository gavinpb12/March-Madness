"""Walk-forward validation run (slow: trains one model per season), cached for notebook 03.

Usage, from the repo root:  python scripts/run_walk_forward.py base|conference|all|matchup
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from march_madness.data import OUT_DIR, load_games
from march_madness.features import team_features, add_matchup_features, feature_columns
from march_madness.model import walk_forward

FEATURE_SETS = {
    "base": dict(conference=False, ratings=False),               # box-score stats, team quality, rankings, seeds
    "conference": dict(conference=True, ratings=False),          # + conference tournament run and bids
    "all": dict(conference=True, ratings=True),                  # + KenPom, Barttorvik, resume and AP poll (men)
    "matchup": dict(conference=True, ratings=True, matchups=True),  # + offense-vs-defense matchup edges
}

name = sys.argv[1]
reg, tourney, seeds = load_games()
cols = ["Season", "Sex", "GameID", "T1_TeamID", "T2_TeamID", "ScoreDiff"]
df = add_matchup_features(tourney[cols], team_features(reg, seeds, **FEATURE_SETS[name]))
df["Won"] = (df["ScoreDiff"] > 0).astype(int)
df["Margin"] = walk_forward(df, feature_columns(df))

df[cols + ["SeedDiff", "Won", "Margin"]].to_csv(OUT_DIR / "walk_forward" / f"{name}.csv", index=False)
print(f"{name}: {len(feature_columns(df))} features, saved")
